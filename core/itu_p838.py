"""
ITU-R P.838-3 specific rain attenuation.

The recommendation models specific attenuation (dB/km) as a power law in rain
rate R (mm/h)::

    gamma_R = k * R**alpha

where ``k`` and ``alpha`` depend on frequency and polarization. ``ITU_P838_TABLE``
holds Table 5 of the recommendation (March 2005) for horizontal and vertical
polarization, 1-1000 GHz.

Interpolation follows the recommendation's own prescription: ``k`` is
interpolated on a log-log scale (log frequency, log k) and ``alpha`` on a
semi-log scale (log frequency, linear alpha).

This is the only copy of Table 5 in the repository's Python code.
``projects/physics_ml/discovery/src/rain_simulator.py`` used to carry a duplicate with a
different interpolation - linear in frequency rather than in log-frequency -
which disagreed with this one between tabulated points (0.00222 against
0.00225 at 7.5 GHz). It now re-exports from here.

Import from here in anything new rather than pasting the table.
"""

from typing import Tuple

import numpy as np

__all__ = ["ITU_P838_TABLE", "get_k_alpha", "specific_attenuation",
           "k_z_coefficients", "attenuation_from_dbz"]

# ITU-R P.838-3 Table 5 (March 2005): frequency (GHz) -> (k, alpha)
ITU_P838_TABLE = {
    "horizontal": {
        1: (2.59e-05, 0.9691), 1.5: (4.43e-05, 1.0185), 2: (8.47e-05, 1.0664),
        2.5: (0.0001321, 1.1209), 3: (0.000139, 1.2322), 3.5: (0.0001155, 1.4189),
        4: (0.0001071, 1.6009), 4.5: (0.000134, 1.6948), 5: (0.0002162, 1.6969),
        5.5: (0.0003909, 1.6499), 6: (0.0007056, 1.5900), 7: (0.001915, 1.4810),
        8: (0.004115, 1.3905), 9: (0.007535, 1.3155), 10: (0.01217, 1.2571),
        11: (0.01772, 1.2140), 12: (0.02386, 1.1825), 13: (0.03041, 1.1586),
        14: (0.03738, 1.1396), 15: (0.04481, 1.1233), 16: (0.05282, 1.1086),
        17: (0.06146, 1.0949), 18: (0.07078, 1.0818), 19: (0.08084, 1.0691),
        20: (0.09164, 1.0568), 21: (0.1032, 1.0447), 22: (0.1155, 1.0329),
        23: (0.1286, 1.0214), 24: (0.1425, 1.0101), 25: (0.1571, 0.9991),
        26: (0.1724, 0.9884), 27: (0.1884, 0.9780), 28: (0.2051, 0.9679),
        29: (0.2224, 0.9580), 30: (0.2403, 0.9485), 31: (0.2588, 0.9392),
        32: (0.2778, 0.9302), 33: (0.2972, 0.9214), 34: (0.3171, 0.9129),
        35: (0.3374, 0.9047), 36: (0.358, 0.8967), 37: (0.3789, 0.8890),
        38: (0.4001, 0.8816), 39: (0.4215, 0.8743), 40: (0.4431, 0.8673),
        41: (0.4647, 0.8605), 42: (0.4865, 0.8539), 43: (0.5084, 0.8476),
        44: (0.5302, 0.8414), 45: (0.5521, 0.8355), 46: (0.5738, 0.8297),
        47: (0.5956, 0.8241), 48: (0.6172, 0.8187), 49: (0.6386, 0.8134),
        50: (0.66, 0.8084), 51: (0.6811, 0.8034), 52: (0.702, 0.7987),
        53: (0.7228, 0.7941), 54: (0.7433, 0.7896), 55: (0.7635, 0.7853),
        56: (0.7835, 0.7811), 57: (0.8032, 0.7771), 58: (0.8226, 0.7731),
        59: (0.8418, 0.7693), 60: (0.8606, 0.7656), 61: (0.8791, 0.7621),
        62: (0.8974, 0.7586), 63: (0.9153, 0.7552), 64: (0.9328, 0.7520),
        65: (0.9501, 0.7488), 66: (0.967, 0.7458), 67: (0.9836, 0.7428),
        68: (0.9999, 0.7400), 69: (1.0159, 0.7372), 70: (1.0315, 0.7345),
        71: (1.0468, 0.7318), 72: (1.0618, 0.7293), 73: (1.0764, 0.7268),
        74: (1.0908, 0.7244), 75: (1.1048, 0.7221), 76: (1.1185, 0.7199),
        77: (1.132, 0.7177), 78: (1.1451, 0.7156), 79: (1.1579, 0.7135),
        80: (1.1704, 0.7115), 81: (1.1827, 0.7096), 82: (1.1946, 0.7077),
        83: (1.2063, 0.7058), 84: (1.2177, 0.7040), 85: (1.2289, 0.7023),
        86: (1.2398, 0.7006), 87: (1.2504, 0.6990), 88: (1.2607, 0.6974),
        89: (1.2708, 0.6959), 90: (1.2807, 0.6944), 91: (1.2903, 0.6929),
        92: (1.2997, 0.6915), 93: (1.3089, 0.6901), 94: (1.3179, 0.6888),
        95: (1.3266, 0.6875), 96: (1.3351, 0.6862), 97: (1.3434, 0.6850),
        98: (1.3515, 0.6838), 99: (1.3594, 0.6826), 100: (1.3671, 0.6815),
        120: (1.4866, 0.6640), 150: (1.5823, 0.6494), 200: (1.6378, 0.6382),
        300: (1.6286, 0.6296), 400: (1.586, 0.6262), 500: (1.5418, 0.6253),
        600: (1.5013, 0.6262), 700: (1.4654, 0.6284), 800: (1.4335, 0.6315),
        900: (1.405, 0.6353), 1000: (1.3795, 0.6396),
    },
    "vertical": {
        1: (3.08e-05, 0.8592), 1.5: (5.74e-05, 0.8957), 2: (9.98e-05, 0.9490),
        2.5: (0.0001464, 1.0085), 3: (0.0001942, 1.0688), 3.5: (0.0002346, 1.1387),
        4: (0.0002461, 1.2476), 4.5: (0.0002347, 1.3987), 5: (0.0002428, 1.5317),
        5.5: (0.0003115, 1.5882), 6: (0.0004878, 1.5728), 7: (0.001425, 1.4745),
        8: (0.00345, 1.3797), 9: (0.006691, 1.2895), 10: (0.01129, 1.2156),
        11: (0.01731, 1.1617), 12: (0.02455, 1.1216), 13: (0.03266, 1.0901),
        14: (0.04126, 1.0646), 15: (0.05008, 1.0440), 16: (0.05899, 1.0273),
        17: (0.06797, 1.0137), 18: (0.07708, 1.0025), 19: (0.08642, 0.9930),
        20: (0.09611, 0.9847), 21: (0.1063, 0.9771), 22: (0.117, 0.9700),
        23: (0.1284, 0.9630), 24: (0.1404, 0.9561), 25: (0.1533, 0.9491),
        26: (0.1669, 0.9421), 27: (0.1813, 0.9349), 28: (0.1964, 0.9277),
        29: (0.2124, 0.9203), 30: (0.2291, 0.9129), 31: (0.2465, 0.9055),
        32: (0.2646, 0.8981), 33: (0.2833, 0.8907), 34: (0.3026, 0.8834),
        35: (0.3224, 0.8761), 36: (0.3427, 0.8690), 37: (0.3633, 0.8621),
        38: (0.3844, 0.8552), 39: (0.4058, 0.8486), 40: (0.4274, 0.8421),
        41: (0.4492, 0.8357), 42: (0.4712, 0.8296), 43: (0.4932, 0.8236),
        44: (0.5153, 0.8179), 45: (0.5375, 0.8123), 46: (0.5596, 0.8069),
        47: (0.5817, 0.8017), 48: (0.6037, 0.7967), 49: (0.6255, 0.7918),
        50: (0.6472, 0.7871), 51: (0.6687, 0.7826), 52: (0.6901, 0.7783),
        53: (0.7112, 0.7741), 54: (0.7321, 0.7700), 55: (0.7527, 0.7661),
        56: (0.773, 0.7623), 57: (0.7931, 0.7587), 58: (0.8129, 0.7552),
        59: (0.8324, 0.7518), 60: (0.8515, 0.7486), 61: (0.8704, 0.7454),
        62: (0.8889, 0.7424), 63: (0.9071, 0.7395), 64: (0.925, 0.7366),
        65: (0.9425, 0.7339), 66: (0.9598, 0.7313), 67: (0.9767, 0.7287),
        68: (0.9932, 0.7262), 69: (1.0094, 0.7238), 70: (1.0253, 0.7215),
        71: (1.0409, 0.7193), 72: (1.0561, 0.7171), 73: (1.0711, 0.7150),
        74: (1.0857, 0.7130), 75: (1.1, 0.7110), 76: (1.1139, 0.7091),
        77: (1.1276, 0.7073), 78: (1.141, 0.7055), 79: (1.1541, 0.7038),
        80: (1.1668, 0.7021), 81: (1.1793, 0.7004), 82: (1.1915, 0.6988),
        83: (1.2034, 0.6973), 84: (1.2151, 0.6958), 85: (1.2265, 0.6943),
        86: (1.2376, 0.6929), 87: (1.2484, 0.6915), 88: (1.259, 0.6902),
        89: (1.2694, 0.6889), 90: (1.2795, 0.6876), 91: (1.2893, 0.6864),
        92: (1.2989, 0.6852), 93: (1.3083, 0.6840), 94: (1.3175, 0.6828),
    },
}


def get_k_alpha(freq_ghz: float, pol: str = "vertical") -> Tuple[float, float]:
    """Return the (k, alpha) power-law coefficients for a frequency and polarization.

    Parameters
    ----------
    freq_ghz
        Frequency in GHz. Values outside the tabulated 1-1000 GHz range are
        clamped to the nearest end of the table.
    pol
        ``"horizontal"`` or ``"vertical"``.

    Notes
    -----
    ``k`` is interpolated log-log and ``alpha`` semi-log, as ITU-R P.838-3
    prescribes. Vertical polarization is tabulated only to 94 GHz.
    """
    if pol not in ITU_P838_TABLE:
        raise ValueError(
            f"pol must be 'horizontal' or 'vertical', got {pol!r}"
        )
    if freq_ghz <= 0:
        raise ValueError(f"freq_ghz must be positive, got {freq_ghz}")

    table = ITU_P838_TABLE[pol]
    freqs = np.array(sorted(table), dtype=float)
    ks = np.array([table[f][0] for f in sorted(table)], dtype=float)
    alphas = np.array([table[f][1] for f in sorted(table)], dtype=float)

    f = float(np.clip(freq_ghz, freqs[0], freqs[-1]))
    log_f = np.log10(f)
    log_freqs = np.log10(freqs)

    k = 10.0 ** np.interp(log_f, log_freqs, np.log10(ks))
    alpha = float(np.interp(log_f, log_freqs, alphas))
    return float(k), alpha


def specific_attenuation(rain_mm_h, freq_ghz: float, pol: str = "vertical"):
    """Specific attenuation in dB/km for rain rate ``rain_mm_h`` (mm/h).

    Accepts a scalar or an array. Negative rain rates are treated as zero.
    """
    k, alpha = get_k_alpha(freq_ghz, pol)
    r = np.clip(np.asarray(rain_mm_h, dtype=float), 0.0, None)
    return k * r**alpha


def k_z_coefficients(freq_ghz: float, pol: str = "vertical",
                     zr_a: float = 200.0, zr_b: float = 1.6) -> Tuple[float, float]:
    """Coefficients ``(c, d)`` of ``k = c * Z**d`` (k in dB/km, Z in mm^6 m^-3).

    Composes the radar relation ``Z = zr_a * R**zr_b`` with the ITU-R P.838-3
    relation ``k = k_itu * R**alpha``: ``c = k_itu * zr_a**(-alpha / zr_b)`` and
    ``d = alpha / zr_b``. Algebraically the same as Z -> R -> k, so it carries both
    drop-size assumptions; it only skips the intermediate rain field.
    """
    k_itu, alpha = get_k_alpha(freq_ghz, pol)
    d = alpha / zr_b
    return k_itu * zr_a ** (-d), d


def attenuation_from_dbz(dbz, freq_ghz: float, pol: str = "vertical",
                         zr_a: float = 200.0, zr_b: float = 1.6,
                         dbz_min: float | None = None):
    """Specific attenuation (dB/km) at a link frequency from radar reflectivity (dBZ).

    Applied pixel by pixel, so it works on a scalar, a NumPy array or an xarray
    DataArray of any shape. ``dbz_min``: reflectivities at or below it (the
    product's no-echo value: -30 in OpenMRG; in OpenRainER it is stored as
    -19.686, so pass -19.6) give 0.
    Missing values stay NaN.
    """
    c, d = k_z_coefficients(freq_ghz, pol, zr_a, zr_b)
    k = c * 10.0 ** (d * dbz / 10.0)
    if dbz_min is not None:
        k = k * (dbz > dbz_min)
    return k


if __name__ == "__main__":
    print("ITU-R P.838-3 coefficients")
    print(f"{'f (GHz)':>8}  {'k_H':>10} {'alpha_H':>8}  {'k_V':>10} {'alpha_V':>8}")
    for f in (7, 10, 15, 18, 23, 26, 38, 60, 73, 80):
        kh, ah = get_k_alpha(f, "horizontal")
        kv, av = get_k_alpha(f, "vertical")
        print(f"{f:>8g}  {kh:>10.4e} {ah:>8.4f}  {kv:>10.4e} {av:>8.4f}")
