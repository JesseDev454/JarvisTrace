# JarvisTrace physical CCTV shoot sheet

**21 separate original clips.** Six physical sessions. Film each row below in standard room light (300-500 lux), dim light (30-80 lux) and safe window backlight. Each take is one uninterrupted export. Aim for 75 seconds per take, about 26 minutes 15 seconds overall.

- Get written site permission and consent from everyone in frame. No passersby or audio. Use a fixed real CCTV camera (intended: **TP-Link Tapo C200**), mounted 2.2-3 m high and tilted 25-40 degrees downward. Disable Auto-Tracking, Patrol, OSD Timestamp/Logo, and force **Day Mode (Color ON, IR OFF)** for dim takes. Do not use handheld or generated video.
- Record untouched native H.264 `stream1` MP4 or MKV at `1920 x 1080`, constant native frame rate (`15, 20, 24, 25, or 30 fps` — Tapo C200 defaults to `15 fps` on v1-v5 and native ~0.8-2.5 Mbps VBR; do NOT artificially transcode to 30 fps or 4 Mbps). Strip Tapo's native G.711 audio track losslessly at capture (`ffmpeg -rtsp_transport tcp -i rtsp://.../stream1 -map 0:v:0 -c:v copy -an`). See [`TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md`](TAPO_C200_PHYSICAL_VALIDATION_GUIDE.md) for full Tapo C200 commissioning and 2.0-second annotation grid instructions.
- Mark distances measured from the lens at 2.5, 5 and 8 metres. Start each take by showing a 30 cm ruler or card at each mark for 3 seconds. Then perform the 60-second action sequence. The times below start AFTER the ruler sequence. Leave a few seconds at the end. Keep the whole take, including the ruler.
- Where practical show each important feature facing the camera and turned away. Record difficult views too. For each target in S01-S04 and S06 take two separate phone photos on a neutral background, one from above and one at 30 degrees. Use reference_photos/<object_id>_ref1.jpg and _ref2.jpg.

## S01 / main - Laptops and stickers

Three similar black laptops, one with a 4 cm round red sticker, one with a NASA sticker, one plain. Add a silver laptop and water bottle.

0-20 s: show all laptops side by side. 20-30 s: lift the red-sticker laptop. 30-50 s: move the bottle beside the NASA laptop. 50-60 s: remove the items.

- [ ] S01/S01_standard_main.mp4
- [ ] S01/S01_dim_main.mp4
- [ ] S01/S01_backlit_main.mp4

## S02 / main - Books and labels

Red Introduction to Algorithms and another red book with a different title. Blue spiral SEN 403 notebooks with printed and handwritten labels, a plain blue notebook and a BIO 101 notebook.

0-20 s: show covers at 2.5 m. 20-40 s: show them at 5 m, turning covers away and back. 40-60 s: stack one underneath another, partly hide the corner and uncover it.

- [ ] S02/S02_standard_main.mp4
- [ ] S02/S02_dim_main.mp4
- [ ] S02/S02_backlit_main.mp4

## S03 / main - Bags and suitcase

Black backpack with white stripes and red zipper, plain black backpack with black zipper, handbag or tote, and a blue wheeled suitcase.

0-15 s: show all bags separately. 15-35 s: put striped backpack on a chair. 35-50 s: carry it behind an obstruction, then set it down. 50-60 s: pick it up and leave.

- [ ] S03/S03_standard_main.mp4
- [ ] S03/S03_dim_main.mp4
- [ ] S03/S03_backlit_main.mp4

## S04 / main - Small electronics

Yellow-cap and black-cap bottles, clear-case and black-case phones, white earbud case, black power bank, USB-C charger, brown wallet, green mug, cardboard box, laptop and notebook.

0-15 s: show objects separately on desk. 15-30 s: put yellow-cap bottle beside laptop and clear-case phone beside notebook. 30-45 s: pick up phone, move bottle to second desk. 45-60 s: show small objects closer, then farther away.

- [ ] S04/S04_standard_main.mp4
- [ ] S04/S04_dim_main.mp4
- [ ] S04/S04_backlit_main.mp4

## S05 / main - Negative control

Desk and chair, coffee cup, box, jacket and plain notebook. Keep laptops, red-zipper backpacks, umbrellas, suitcases and SEN 403 labels out of the entire view.

0-60 s: walk through naturally. Move the cup and jacket. Check background and reflections for prohibited objects. Record any accidental appearance honestly.

- [ ] S05/S05_standard_main.mp4
- [ ] S05/S05_dim_main.mp4
- [ ] S05/S05_backlit_main.mp4

## S06 / case - Carry the rigid case

Rigid handled case and similar-coloured soft bag beside a bench. Use a new location, participant and physical items compared to development footage.

0-20 s: walk past the case, sit near it. 20-35 s: rest hand on handle without moving case. 35-50 s: lift and carry case. 50-60 s: set down and leave. Keep soft bag still.

- [ ] S06/S06_standard_case.mp4
- [ ] S06/S06_dim_case.mp4
- [ ] S06/S06_backlit_case.mp4

## S06 / bag - Carry the soft bag

Same two objects, same setup. Keep the rigid case stationary throughout.

0-20 s: walk by and sit near bag. 20-35 s: touch it without moving it. 35-50 s: lift and carry only the soft bag. 50-60 s: set it down and leave.

- [ ] S06/S06_standard_bag.mp4
- [ ] S06/S06_dim_bag.mp4
- [ ] S06/S06_backlit_bag.mp4

## Delivery

Keep the original names if your camera assigns them. Change the file column in clips.csv to match. The names above are suggested labels only. Fill in the actual session code, room/camera setup code and timezone, e.g. Africa/Lagos. Use one distinct session per S number. Reuse the same S06 session code for both actions. Record the camera settings, real distances and actual event times in notes.csv. Use recording-relative seconds from the original file including the ruler, not the script times. Record SHA-256 digests of all originals and photos at offload.

Keep these 21 tests sealed and separate from development. Do not send footage containing unauthorized people. If calibration is needed, collect separate repeats in a different room and session using different physical items. Do not cut a test file into calibration clips. Two reviewers independently review the whole clips, then reconcile the final labels sheet before sealing. Leave uncertain features uncertain. Do not infer absence from these directions or from model predictions.
