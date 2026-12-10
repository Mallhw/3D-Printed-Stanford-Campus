# Find My Stanford Map

A 3D-printed map of Stanford that sits on an LED grid. Each light shows where a friend is by hooking it up to find my.

![The map](<img width="768" height="1024" alt="52D8E600-5E52-46D8-9847-EC16257FE770_1_105_c" src="https://github.com/user-attachments/assets/5799a2b5-cb95-4c4b-8367-57d9d1f95f48" />)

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
