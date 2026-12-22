# Capturing real data for this project (about 30 minutes)

The project needs two kinds of photos from **your own phone camera**. The calibration photos in
`sample_inputs/calib_board/` are real OpenCV demo photos from someone else's 640x480 camera: they show that the
calibration code works (RMS about 0.41 px) but must NOT be used with your produce photos, because camera
intrinsics belong to one specific camera and zoom setting.

## 1. Calibration photos (once per camera and zoom setting)
1. Print the board: `python tools/make_checkerboard.py`, then print `tools/checkerboard_9x6_25mm_A4.png`
   on A4 landscape at **100% / Actual size**. Measure one square with a ruler: it must be 25 mm.
   Stick the page on something flat and stiff.
2. Take 12-20 photos of the board from different angles and distances, filling much of the frame, board fully
   visible, in focus. Keep the same zoom you will use for produce (do not use digital zoom).
3. Put them in `raw/calib/`.

## 2. Produce photos
- Flat surface with a plain background that contrasts with the fruit (white paper for dates or tomatoes, dark cloth
  for pale fruit). Even light, no hard shadows.
- Put a **reference object in the same frame**: a credit/ID card is a good default, 85.6 x 54.0 mm (ISO ID-1), or a
  ruler segment. Lay it flat on the same plane as the fruit, not touching it.
- Camera pointing straight down (top view), 50-70 cm above the surface, same zoom as calibration.
- 3-10 fruit per photo, not touching or overlapping. 10-20 photos is plenty. Put them in `raw/produce/`.
- Optional but valuable: measure a few fruit with a ruler or caliper and write the numbers down, to check the output.

Accuracy note: the scale is exact on the surface plane, but a fruit is 3D. A 6 cm tall fruit at 60 cm camera height
reads about 5% large at its widest part. Photographing from higher up (and zooming slightly) reduces this.

## 3. Prepare and run
Calibration and produce photos must have the same width (main.py shrinks produce photos to 1800 px wide, but
calibration reads full size), so resize both sets with the same value:
```bash
python tools/resize_images.py --in raw/calib   --out sample_inputs/calib_board --width 1600
python tools/resize_images.py --in raw/produce --out sample_inputs/produce    --width 1600
```
Remove the demo OpenCV photos from `sample_inputs/calib_board/` first (or use a different folder name).

Calibrate (this overwrites `sample_inputs/calibration.json`; the RMS should be below about 1 px):
```bash
python main.py --calib-images-dir sample_inputs/calib_board --square-size-mm 25 --input-dir sample_inputs/produce --ref-length-mm 85.6 --ref-length-px 400
```
(the 400 here is a placeholder: step 4 gives the real value, so run the next step and then re-run without
`--calib-images-dir`.)

## 4. Measure the reference in pixels
```bash
python tools/measure_ref_px.py --image sample_inputs/produce/<one photo>.jpg --ref-length-mm 85.6
```
Click the two ends of the card's long edge. It prints the exact `main.py` command to run for photos taken at the
same height and zoom. Use a new measurement if you change height or zoom.

## 5. Check your results
The sizer segments every object, so it also measures the reference card. That row should read about 85.6 x 54.0 mm:
a free check of the scale. Compare a few fruit rows with your ruler measurements.
