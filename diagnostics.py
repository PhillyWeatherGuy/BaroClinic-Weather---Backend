# diagnostics.py
# Vectorized atmospheric dynamics & thermodynamics helpers for BaroClinic backend.
import numpy as np
import cv2

EARTH_RADIUS = 6371229.0   # m
OMEGA_EARTH = 7.2921e-5    # rad/s
GRAVITY = 9.80665          # m/s^2
R_DRY = 287.05             # J/(kg K)
CP_DRY = 1004.0            # J/(kg K)
L_VAP = 2.5e6              # J/kg
KAPPA = R_DRY / CP_DRY     # ~0.2857


def smooth_2d(arr, sigma=1.1):
    """Light Gaussian smoothing with cyclic longitude wrap and replicated poles."""
    clean = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if sigma <= 0:
        return clean
    pad = max(3, min(clean.shape[1] - 1, int(round(sigma * 3.0))))
    padded = np.pad(clean, ((0, 0), (pad, pad)), mode="wrap")
    ksize = pad * 2 + 1
    blurred = cv2.GaussianBlur(padded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[:, pad:-pad]


def grid_metrics(lats_deg, lons_deg):
    """
    Returns (dx, dy, f_coriolis) for a regular lat/lon grid (H, W).
    Handles descending latitudes (90 -> -90) so d/dy always points North.
    """
    lat_rad = np.deg2rad(lats_deg.astype(np.float64))
    dlat_rad = np.gradient(lat_rad)
    # Force positive northward spacing sign when computing northward derivative
    dlon_rad = np.deg2rad(np.abs(np.median(np.diff(lons_deg.astype(np.float64)))))

    cos_lat = np.maximum(0.08, np.cos(lat_rad))[:, None]
    dx = EARTH_RADIUS * cos_lat * dlon_rad               # shape (H, 1)
    dy = EARTH_RADIUS * dlat_rad[:, None]                # shape (H, 1), negative if N->S
    f = (2.0 * OMEGA_EARTH * np.sin(lat_rad))[:, None]   # shape (H, 1)
    return dx.astype(np.float32), dy.astype(np.float32), f.astype(np.float32)


def d_dx(arr, dx):
    """Cyclic zonal derivative (zero seam artifact at +-180°)."""
    return ((np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)) / (2.0 * dx)).astype(np.float32)


def d_dy(arr, dy):
    """Meridional derivative pointing North."""
    return (np.gradient(arr, axis=0) / dy).astype(np.float32)


def compute_temp_advection_and_frontogenesis(t_k, u_ms, v_ms, lats, lons):
    """
    Returns:
      adv_c_hr:  Temperature advection in °C/hr (-V · ∇T * 3600)
      fronto:    2D Petterssen frontogenesis in K / 100km / 3hr
    """
    dx, dy, _ = grid_metrics(lats, lons)
    t_s = smooth_2d(t_k, sigma=1.1)
    u_s = smooth_2d(u_ms, sigma=1.1)
    v_s = smooth_2d(v_ms, sigma=1.1)

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    adv_c_hr = -(u_s * dT_dx + v_s * dT_dy) * 3600.0

    du_dx = d_dx(u_s, dx)
    du_dy = d_dy(u_s, dy)
    dv_dx = d_dx(v_s, dx)
    dv_dy = d_dy(v_s, dy)

    grad_mag = np.hypot(dT_dx, dT_dy)
    grad_safe = np.maximum(1e-7, grad_mag)

    # Petterssen 2D kinematic frontogenesis: d|∇T|/dt following horizontal flow
    num = (
        -dT_dx * (du_dx * dT_dx + dv_dx * dT_dy)
        -dT_dy * (du_dy * dT_dx + dv_dy * dT_dy)
    )
    fronto_si = np.where(grad_mag > 1e-6, num / grad_safe, 0.0)
    # K/m/s -> K / 100km / 3hr
    fronto = fronto_si * 1e5 * 10800.0
    return adv_c_hr.astype(np.float32), fronto.astype(np.float32)


def compute_q_vector(t_k, z_m2s2, level_hpa, lats, lons):
    """
    Computes geostrophic Q-vector magnitude (scaled 1e13) and Q-vector divergence (scaled 1e16).
    Masks the equatorial band (|lat| < 5°) to avoid division-by-zero in Coriolis f.
    """
    dx, dy, f = grid_metrics(lats, lons)
    eq_taper = np.clip((np.abs(lats) - 5.0) / 5.0, 0.0, 1.0)[:, None].astype(np.float32)
    f_safe = np.where(np.abs(f) < 1.2e-5, np.where(f >= 0, 1.2e-5, -1.2e-5), f)

    t_s = smooth_2d(t_k, sigma=1.6)
    phi_s = smooth_2d(z_m2s2, sigma=1.6)

    # Geostrophic wind
    u_g = -(1.0 / f_safe) * d_dy(phi_s, dy) * eq_taper
    v_g = (1.0 / f_safe) * d_dx(phi_s, dx) * eq_taper

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    dug_dx = d_dx(u_g, dx)
    dug_dy = d_dy(u_g, dy)
    dvg_dx = d_dx(v_g, dx)
    dvg_dy = d_dy(v_g, dy)

    p_pa = float(level_hpa) * 100.0
    coef = -(R_DRY / p_pa)
    q1 = coef * (dug_dx * dT_dx + dvg_dx * dT_dy)
    q2 = coef * (dug_dy * dT_dx + dvg_dy * dT_dy)

    q_mag = np.hypot(q1, q2) * 1e13 * eq_taper
    q_div = (d_dx(q1, dx) + d_dy(q2, dy)) * 1e16 * eq_taper
    return q_mag.astype(np.float32), q_div.astype(np.float32)


def compute_ivt_or_layer_transport(q_dict, u_dict, v_dict, levels_hpa, as_mean_gkg_ms=False):
    """
    Trapezoidal pressure integral for Integrated Vapor Transport (kg/m/s):
      IVT = (1/g) * sqrt((∫ q u dp)^2 + (∫ q v dp)^2)
    If as_mean_gkg_ms=True, returns layer-mean moisture transport in (g/kg)*(m/s).
    """
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)  # e.g. 1000 -> 300
    if as_mean_gkg_ms:
        q_stack = np.stack([q_dict[l] for l in lvls], axis=0) * 1000.0  # kg/kg -> g/kg
        u_stack = np.stack([u_dict[l] for l in lvls], axis=0)
        v_stack = np.stack([v_dict[l] for l in lvls], axis=0)
        return np.hypot(np.mean(q_stack * u_stack, axis=0), np.mean(q_stack * v_stack, axis=0)).astype(np.float32)

    qu_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    qv_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    for i in range(len(lvls) - 1):
        p0, p1 = lvls[i], lvls[i + 1]
        dp_pa = float(p0 - p1) * 100.0  # positive
        qu_int += 0.5 * (q_dict[p0] * u_dict[p0] + q_dict[p1] * u_dict[p1]) * dp_pa
        qv_int += 0.5 * (q_dict[p0] * v_dict[p0] + q_dict[p1] * v_dict[p1]) * dp_pa

    return (np.hypot(qu_int, qv_int) / GRAVITY).astype(np.float32)


def compute_kuchera_slr(t_levels_dict):
    """
    Kuchera Snow-to-Liquid Ratio from max temperature (K) in the lowest ~500mb (1000..500 hPa).
    """
    t_max = np.maximum.reduce([np.nan_to_num(arr, nan=273.15) for arr in t_levels_dict.values()])
    slr = np.where(
        t_max > 271.16,
        np.maximum(5.0, 12.0 + 2.0 * (271.16 - t_max)),
        np.minimum(30.0, 12.0 + (271.16 - t_max))
    )
    return slr.astype(np.float32)


def compute_snow_depth_inches(sd_m_we, rsn_kg_m3):
    """Converts IFS snow depth (m water equiv) + snow density (kg/m^3) to physical snow depth in inches."""
    sd_clean = np.maximum(0.0, np.nan_to_num(sd_m_we, nan=0.0))
    rsn_safe = np.maximum(50.0, np.nan_to_num(rsn_kg_m3, nan=150.0))
    depth_m = (sd_clean * 1000.0) / rsn_safe
    return (depth_m * 39.3701).astype(np.float32)


def compute_saturated_theta_e(t_k, p_hpa):
    """Saturated equivalent potential temperature θe* (K)."""
    t_s = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0)
    p_pa = float(p_hpa) * 100.0
    theta = t_s * ((1000.0 / float(p_hpa)) ** KAPPA)
    es = 611.2 * np.exp((17.67 * (t_s - 273.15)) / np.maximum(1.0, t_s - 29.65))
    ws = 0.622 * es / np.maximum(100.0, p_pa - es)
    ws = np.clip(ws, 0.0, 0.08)
    return (theta * np.exp((L_VAP * ws) / (CP_DRY * t_s))).astype(np.float32)


def compute_layer_sepv(t_bot, u_bot, v_bot, p_bot, t_top, u_top, v_top, p_top, lats, lons):
    """
    Saturated Equivalent Potential Vorticity (SEPV) in PVU for a pressure layer [p_bot, p_top].
    """
    dx, dy, f = grid_metrics(lats, lons)
    dp_pa = float(p_top - p_bot) * 100.0  # negative (pressure decreases upward)

    te_bot = smooth_2d(compute_saturated_theta_e(t_bot, p_bot), sigma=1.2)
    te_top = smooth_2d(compute_saturated_theta_e(t_top, p_top), sigma=1.2)
    te_mid = 0.5 * (te_bot + te_top)

    u_mid = smooth_2d(0.5 * (u_bot + u_top), sigma=1.2)
    v_mid = smooth_2d(0.5 * (v_bot + v_top), sigma=1.2)

    du_dp = (smooth_2d(u_top, 1.2) - smooth_2d(u_bot, 1.2)) / dp_pa
    dv_dp = (smooth_2d(v_top, 1.2) - smooth_2d(v_bot, 1.2)) / dp_pa
    dte_dp = (te_top - te_bot) / dp_pa
    dte_dx = d_dx(te_mid, dx)
    dte_dy = d_dy(te_mid, dy)

    zeta = d_dx(v_mid, dx) - d_dy(u_mid, dy)
    abs_vort = f + zeta

    # Ertel PV formula in pressure coordinates with θe* (1 PVU = 1e-6 K m^2 / (kg s)):
    # PV = -g * [(ζ_p + f) ∂θ/∂p + (∂u/∂p)(∂θ/∂y) - (∂v/∂p)(∂θ/∂x)]
    sepv = -GRAVITY * (du_dp * dte_dy - dv_dp * dte_dx + abs_vort * dte_dp) * 1e6
    return np.clip(sepv, -20.0, 20.0).astype(np.float32)


def compute_2pvu_theta(t_dict, u_dict, v_dict, levels_hpa, lats, lons, target_pvu=2.0):
    """
    Finds the dynamic tropopause (|PV| = 2.0 PVU) across upper pressure levels
    using full pressure-coordinate Ertel PV (including the baroclinic tilting term)
    and searches top-down so tropopause folds match standard dynamic tropopause maps.
    Interpolates Potential Temperature θ (K), clamped to [170, 550] K.
    """
    dx, dy, f = grid_metrics(lats, lons)
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)  # e.g. 500 -> 100
    n_lvl = len(lvls)
    H, W = lats.shape[0], lons.shape[0]

    p_pa = np.array([l * 100.0 for l in lvls], dtype=np.float32)
    u_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    v_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    theta_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    abs_vort_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dx_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dy_3d = np.zeros((n_lvl, H, W), dtype=np.float32)

    for i, l in enumerate(lvls):
        t_s = smooth_2d(t_dict[l], sigma=0.7)
        u_s = smooth_2d(u_dict[l], sigma=0.7)
        v_s = smooth_2d(v_dict[l], sigma=0.7)
        u_3d[i] = u_s
        v_3d[i] = v_s
        theta_3d[i] = t_s * ((1000.0 / float(l)) ** KAPPA)
        abs_vort_3d[i] = f + (d_dx(v_s, dx) - d_dy(u_s, dy))
        dtheta_dx_3d[i] = d_dx(theta_3d[i], dx)
        dtheta_dy_3d[i] = d_dy(theta_3d[i], dy)

    dtheta_dp = np.gradient(theta_3d, p_pa, axis=0)
    du_dp = np.gradient(u_3d, p_pa, axis=0)
    dv_dp = np.gradient(v_3d, p_pa, axis=0)

    # Full pressure-coordinate Ertel PV magnitude (1 PVU = 1e-6 K m^2 / (kg s))
    pv_3d = np.abs(
        -GRAVITY * (du_dp * dtheta_dy_3d - dv_dp * dtheta_dx_3d + abs_vort_3d * dtheta_dp) * 1e6
    )

    # Search top-down (e.g. 100 hPa -> 500 hPa) for first drop from >= target_pvu to < target_pvu
    out_theta = np.full((H, W), np.nan, dtype=np.float32)
    for i in range(n_lvl - 2, -1, -1):
        pv_hi, pv_lo = pv_3d[i + 1], pv_3d[i]
        th_hi, th_lo = theta_3d[i + 1], theta_3d[i]
        cross = np.isnan(out_theta) & (pv_hi >= target_pvu) & (pv_lo < target_pvu)
        if np.any(cross):
            frac = (pv_hi[cross] - target_pvu) / np.maximum(1e-4, pv_hi[cross] - pv_lo[cross])
            out_theta[cross] = th_hi[cross] + np.clip(frac, 0.0, 1.0) * (th_lo[cross] - th_hi[cross])

    # Fallback: where always >= 2 PVU use bottom θ; where always < 2 PVU use top θ
    out_theta = np.where(np.isnan(out_theta) & (pv_3d[0] >= target_pvu), theta_3d[0], out_theta)
    out_theta = np.where(np.isnan(out_theta), theta_3d[-1], out_theta)
    return np.clip(out_theta, 170.0, 550.0).astype(np.float32)
