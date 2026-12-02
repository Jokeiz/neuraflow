# After the car Transolver run finishes

Kaggle notebook shlok0202/neuraflow-drivaernet-transolver, Version 2 ("Version 2 stable fp32 residual"),
started 1 November 2026 at 15:31 IST, ends at about 02:45 IST on 2 November. Approved downloads: the six
render cars (render/*.npz), metrics.json, history.json, test_per_car.csv, test_full_resolution.csv and
car_transolver_fp16.pt.

1. Log: check "Successfully ran", the epoch lines, "test, stored sample" and "test, full resolution".
2. Download to 7_Code/cars3d/results (render cars into results/render). Chrome asks where to save each
   file; type the full quoted path in the Save As dialog. Small csv and json files may open as a page:
   copy their text into the file instead.
3. Figures and summary (Linux shell):
   `python3 7_Code/cars3d/plot_car_results.py` then `python3 NeuraFlow_Studio/scripts/plot_speed_cars.py`
4. Studio viewer: `python3 NeuraFlow_Studio/scripts/build_view3d.py --car <id>` for each car (one call
   each, about 2.5 minutes), then `python3 NeuraFlow_Studio/scripts/build_view3d.py` and
   `python3 NeuraFlow_Studio/scripts/build_studio_web.py`.
5. Steps 5, 6 and 7b in one go (Windows, detached): `powershell -NoProfile -ExecutionPolicy Bypass -File
   7_Code\cars3d\after_training_renders.ps1` (log in 7_Code\render3d\logs). Run step 3 first: the panels read
   the measured GPU time from cars3d_transolver.json. By hand:
   Blender studio (Windows, one Blender at a time, started detached with Win32_Process Create so a long
   render does not hold the shell; NF_DEVICE=CPU keeps a quick test off the GPU):
   `python 7_Code\render3d\run_studio.py stills 7_Code\cars3d\results\render ai,err`
   `python 7_Code\render3d\run_studio.py turntable 7_Code\cars3d\results\render\F_D_WM_WW_1877.npz ai 180`
   The ai and err paths were tested on 1 November on a synthetic render file (p_cfd and p_ai).
6. Panels, galleries and the video:
   Linux shell: `NF_CAR_OUT=<project>/5_Figures/Renders3D/cars/studio python3 7_Code/render3d/compose_cars.py panels 7_Code/cars3d/results/render`
   and `... compose_cars.py gallery 7_Code/cars3d/results/render ai` (then `err`).
   Windows: `set NF_COMPOSE_ONLY=1` then `python 7_Code\render3d\encode_turntable.py --pair <cfd frames> <ai frames> <out mp4> "<title>"`,
   then `blender -b --factory-startup -P 7_Code\render3d\blender_encode.py -- <the _frames_ folder next to the mp4> <out mp4> 30`.
   Frames: 5_Figures\Renders3D\cars\studio\frames\F_D_WM_WW_1877_cfd_turntable and ..._ai_turntable; name the
   video videos\F_D_WM_WW_1877_cfd_vs_model_turntable.mp4 (the showreel looks for its _frames_ folder), and the
   same for N_S_WW_WM_256 once its model turntable is rendered.
7b. Showreel: `python 7_Code\render3d\showreel.py`, then blender_encode.py on
   5_Figures\Renders3D\showreel\_frames_showreel into 5_Figures\Renders3D\showreel\neuraflow_showreel.mp4 (30 fps).
7. Docs: results note of 1 November (car model results, speed for cars), README status, PLAN targets.
8. If validation was still falling and the GPU quota allows, a resumed Version 3: in the editor, Add Input,
   Your Work, this notebook's Version 2 output, then Save Version, Save and Run All (GPU T4 x2). Without
   the input a commit starts from scratch. Check the log for "resumed from" in the first minutes; the
   notebook then trains from ckpt/last.pt with 0.3 times the peak learning rate and a fresh schedule.
   Quota: about 15 GPU hours left this week after Version 2 (Version 1 used 3.5, Version 2 about 11.3).
