# Find My Stanford Map

A 3D-printed map of Stanford that sits on an LED grid. Each light shows where a friend is by hooking it up to find my.

![The map](docs/IMG_0936.jpeg)

Took the LED Matrix Board found on Amazon [link](https://www.amazon.com/Compatible-Raspberry-Brightness-Adjustable-Chainable/dp/B0HDSXSF4N/ref=zg_bs_g_306756011_d_sccl_4/146-6618766-7270320?psc=1) and wired an ESP32 to it.

![The map](docs/IMG_0944.jpeg)

## View it in 3D

- [Whole map](models/miniskyline_whole_map.stl)
- [60 mm sample](models/miniskyline_sample_60mm.stl) (flip it to see the LED cells)

## Build

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python build_terrain.py                  # terrain from USGS + OpenStreetMap
.venv/bin/python -I convert_3mf.py model.3mf       # or convert a Mini Skyline model
```

Printable tiles are written to `~/Documents/stanford-lightmap`.

## Credits

USGS 3D Elevation Program, © OpenStreetMap contributors (ODbL), and [Mini Skyline](https://miniskyline.com) ([full attribution](models/MINISKYLINE_ATTRIBUTION.txt)).
