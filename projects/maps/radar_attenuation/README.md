# radar_attenuation: rain attenuation maps from radar

What would a link of a given frequency and polarization lose per kilometre, at every radar
pixel? A specific-attenuation map k (dB/km), made from radar reflectivity alone.

Three events per network, each drawn at the step with the most pixels above 35 dBZ:

![Sweden](results/sweden_openmrg.png)
![Italy](results/italy_openrainer.png)

The OpenRainER maxima of 24.0 dB/km (25 GHz) and 36.5 dB/km (38 GHz) on two different days are
the 60 dBZ clip, not the storms' peaks.

## Method

Pixel by pixel, straight from reflectivity: `k = c * Z**d`, with `Z = 10**(dBZ/10)`
(`core/itu_p838.py`: `attenuation_from_dbz`, `k_z_coefficients`). The coefficients compose
the radar relation `Z = a R**b` with ITU-R P.838-3 `k = k_f R**alpha_f`:
`c = k_f a**(-alpha_f/b)`, `d = alpha_f/b`. That is the same as Z -> R -> k, without the
intermediate rain field.

| | OpenMRG | OpenRainER |
|---|---|---|
| input | `radar.nc`, dBZ, 2 km polar stereographic, 5 min | `RADref_YYYYMM.nc`, dBZ, ~1 km lat/lon, 5 min |
| Z-R | 200 / 1.5, from the file's `zr_a`/`zr_b` | 200 / 1.6, assumed (none published; a fit against `RADrain` gives ~190 / 1.67) |
| no echo | -30 dBZ | stored as -19.686 dBZ, so the threshold is -19.6 |

To show the map on another grid, compute k on the radar grid first and resample afterwards:
`d != 1`, so averaging rain and then converting is not the same as converting and averaging.

## Assumptions

- One fixed Z-R and the ITU drop-size distribution; the two are not derived from the same
  drop-size distribution, and no disdrometer data is available to do so.
- Reflectivity is measured aloft, after the provider's processing (clutter removal, compositing,
  OpenRainER clipped at 60 dBZ); the radar's own C-band attenuation is not known to be corrected.
- The map is the rain map in other units: it adds no information beyond Z and the two relations.

## Run

```bash
python projects/maps/radar_attenuation/src/attenuation_maps.py --fetch 202109 202208   # once, ~75 MB a month
python projects/maps/radar_attenuation/src/attenuation_maps.py
```

`--fetch` pulls one month out of the 1.6 GB `RADref.tar` on Zenodo by range requests.
