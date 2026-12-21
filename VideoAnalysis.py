"""Object Motion Analyser: video tracking with ruler calibration and handheld-camera compensation.

Install: pip install opencv-contrib-python numpy matplotlib pillow
Run:    python object_motion_analyser.py

Assumption: object and ruler lie approximately in the same plane. Camera motion is
estimated from features in a selected static background/ruler region.
"""
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2
import numpy as np
import csv
import os
from PIL import Image, ImageTk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

USE_STABILISATION = False   # False = camera on a tripod: skip step 1, never skip frames


def fit_window(name, frame, max_w=1400, max_h=850):
    """Open a resizable OpenCV window that fits the screen. Clicks still give full-size pixel coordinates."""
    h, w = frame.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, int(w * s), int(h * s))


class MotionAnalyser:
    def __init__(self, root):
        self.root = root
        root.title('Object Motion Analyser')
        root.geometry('1400x850')
        self.cap = None
        self.path = None
        self.frame = None
        self.display_frame = None
        self.photo = None
        self.playing = False
        self.frame_idx = 0
        self.fps = 30.0
        self.total = 0
        self.tracker = None
        self.object_box = None
        self.ref_gray = None
        self.ref_kp = None
        self.ref_desc = None
        self.stab_mask = None
        self.ref_object_point = None
        self.ruler_origin = None
        self.ruler_unit = None  # reference-image pixels per cm, with axis vector
        self.records = []
        self.last_valid_xy = None
        self.orb = cv2.ORB_create(nfeatures=2500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._build_ui()

    def _build_ui(self):
        bar = tk.Frame(self.root, padx=8, pady=6)
        bar.pack(fill='x')
        for label, cmd in [('Open video', self.open_video), ('1. Select background / ruler region', self.select_stabilisation),
                           ('2. Calibrate ruler', self.calibrate_ruler), ('3. Select object', self.select_object),
                           ('Start / Pause', self.toggle_play), ('Step frame', self.step_frame),
                           ('Export CSV', self.export_csv), ('Reset analysis', self.reset_analysis)]:
            tk.Button(bar, text=label, command=cmd).pack(side='left', padx=3)
        self.status = tk.StringVar(value='Open a video to begin.')
        tk.Label(self.root, textvariable=self.status, anchor='w', padx=10).pack(fill='x')

        body = tk.PanedWindow(self.root, orient='horizontal', sashrelief='raised')
        body.pack(fill='both', expand=True, padx=8, pady=8)
        left = tk.Frame(body)
        right = tk.Frame(body)
        body.add(left, minsize=550)
        body.add(right, minsize=500)
        self.video_label = tk.Label(left, bg='#171717')
        self.video_label.pack(fill='both', expand=True)
        self.time_label = tk.Label(left, text='00:00.000', anchor='w')
        self.time_label.pack(fill='x')

        self.fig = Figure(figsize=(7, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title('Object displacement relative to ruler')
        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('Displacement (cm)')
        self.ax.grid(True, alpha=.3)
        self.line_x, = self.ax.plot([], [], label='X displacement')
        self.line_y, = self.ax.plot([], [], label='Y displacement')
        self.ax.legend(loc='best')
        self.plot_canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.plot_canvas.get_tk_widget().pack(fill='both', expand=True)
        self.readout = tk.StringVar(value='X: — cm    Y: — cm')
        tk.Label(right, textvariable=self.readout, font=('Segoe UI', 15, 'bold')).pack(pady=8)
        self.root.protocol('WM_DELETE_WINDOW', self.close)

    def set_status(self, msg):
        self.status.set(msg)
        self.root.update_idletasks()

    def open_video(self):
        p = filedialog.askopenfilename(filetypes=[('Video files', '*.mp4 *.avi *.mov *.mkv *.m4v'), ('All files', '*.*')])
        if not p: return
        if self.cap: self.cap.release()
        self.cap = cv2.VideoCapture(p)
        if not self.cap.isOpened():
            messagebox.showerror('Video error', 'Could not open this video.')
            return
        self.path = p
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_idx = 0
        self.records = []
        self.playing = False
        self.tracker = None
        self.object_box = None
        self.ref_gray = self.ref_kp = self.ref_desc = self.stab_mask = None
        self.ruler_origin = self.ruler_unit = None
        self.last_valid_xy = None
        self.read_frame()
        self.set_status(f'{os.path.basename(p)} | {self.fps:.2f} fps | {self.total} frames. Select a static background region first.')

    def read_frame(self):
        if not self.cap: return False
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        ok, frame = self.cap.read()
        if not ok: return False
        self.frame = frame
        self.show_frame()
        return True

    def show_frame(self):
        if self.frame is None: return
        img = self.frame.copy()
        if self.object_box is not None:
            x,y,w,h = map(int, self.object_box)
            cv2.rectangle(img, (x,y), (x+w,y+h), (0,220,80), 2)
            cv2.circle(img, (x+w//2,y+h//2), 4, (0,0,255), -1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h,w = rgb.shape[:2]
        maxw = max(400, self.video_label.winfo_width())
        maxh = max(300, self.video_label.winfo_height())
        scale = min(maxw/w, maxh/h)
        rgb = cv2.resize(rgb, (int(w*scale), int(h*scale)))
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=self.photo)
        t = self.frame_idx / self.fps
        self.time_label.configure(text=f'Frame {self.frame_idx}/{max(0,self.total-1)}   |   {t:.3f} s')

    def select_stabilisation(self):
        if self.frame is None: return
        fit_window('Select STATIC background/ruler area (avoid moving object), ENTER to accept', self.frame)
        roi = cv2.selectROI('Select STATIC background/ruler area (avoid moving object), ENTER to accept', self.frame, False, False)
        cv2.destroyWindow('Select STATIC background/ruler area (avoid moving object), ENTER to accept')
        x,y,w,h = map(int, roi)
        if w < 30 or h < 30:
            self.set_status('Background selection cancelled or too small.')
            return
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray)
        mask[y:y+h, x:x+w] = 255
        kp, desc = self.orb.detectAndCompute(gray, mask)
        if desc is None or len(kp) < 12:
            messagebox.showwarning('Not enough features', 'Choose a textured, static area with visible detail. Avoid blank surfaces and moving objects.')
            return
        self.ref_gray, self.ref_kp, self.ref_desc, self.stab_mask = gray, kp, desc, mask
        self.set_status(f'Background reference set ({len(kp)} features). Calibrate the ruler next.')

    def calibrate_ruler(self):
        if self.frame is None: return
        if USE_STABILISATION and self.ref_gray is None:
            messagebox.showinfo('Background first', 'Select the static background/ruler region first.')
            return
        pts = []
        clone = self.frame.copy()
        win = 'Click ruler start, then ruler end; press ESC to cancel'
        def click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
                pts.append((x,y))
        fit_window(win, self.frame)
        cv2.setMouseCallback(win, click)
        while True:
            view = clone.copy()
            for p in pts: cv2.circle(view, p, 7, (0,0,255), -1)
            if len(pts)==2: cv2.line(view, pts[0], pts[1], (0,255,0), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(20) & 0xff
            if len(pts)==2 or key==27: break
        cv2.destroyWindow(win)
        if len(pts)!=2: return
        dist = simpledialog.askfloat('Ruler calibration', 'Real distance between selected points (cm):', minvalue=0.001)
        if not dist: return
        vec = np.array(pts[1], dtype=float)-np.array(pts[0], dtype=float)
        px = np.linalg.norm(vec)
        if px < 5: return
        self.ruler_origin = np.array(pts[0], dtype=float)
        # Unit vectors in ruler coordinates: x along ruler, y perpendicular to ruler.
        ex = vec / px
        ey = np.array([-ex[1], ex[0]])
        self.ruler_unit = (ex, ey, px / dist)
        self.set_status(f'Ruler calibrated: {px/dist:.3f} pixels/cm. Tracking will be expressed in ruler-aligned X/Y.')

    def _new_tracker(self):
        # CSRT is in opencv-contrib-python; fall back to KCF if needed.
        if hasattr(cv2, 'TrackerCSRT_create'): return cv2.TrackerCSRT_create()
        if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerCSRT_create'): return cv2.legacy.TrackerCSRT_create()
        if hasattr(cv2, 'TrackerKCF_create'): return cv2.TrackerKCF_create()
        if hasattr(cv2, 'legacy') and hasattr(cv2.legacy, 'TrackerKCF_create'): return cv2.legacy.TrackerKCF_create()
        raise RuntimeError('No CSRT/KCF tracker found. Install opencv-contrib-python.')

    def select_object(self):
        if self.frame is None: return
        if self.ruler_unit is None or (USE_STABILISATION and self.ref_gray is None):
            messagebox.showinfo('Calibration required', 'Select the background region and calibrate the ruler first.')
            return
        fit_window('Select object to track, ENTER to accept', self.frame)
        roi = cv2.selectROI('Select object to track, ENTER to accept', self.frame, False, False)
        cv2.destroyWindow('Select object to track, ENTER to accept')
        x,y,w,h = map(int, roi)
        if w < 3 or h < 3: return
        try: self.tracker = self._new_tracker()
        except Exception as e:
            messagebox.showerror('Tracker unavailable', str(e)); return
        self.object_box = (x,y,w,h)
        self.tracker.init(self.frame, self.object_box)
        self.ref_object_point = np.array([x+w/2, y+h/2], dtype=float)
        self.records = []
        self.last_valid_xy = None
        self._record_current(self.ref_object_point, 1.0)
        self.show_frame()
        self.set_status('Object selected. Start playback to track. If the box drifts, pause and reselect the object.')

    def estimate_camera_transform(self, current_gray):
        # Detect across the current frame: handheld motion shifts the selected reference ROI.
        # Matching against the reference descriptors still restricts the estimate
        # to features originally selected in the static background region.
        kp2, desc2 = self.orb.detectAndCompute(current_gray, None)
        if desc2 is None or len(kp2) < 8: return None, 0
        pairs = self.matcher.knnMatch(self.ref_desc, desc2, k=2)
        good = [m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance < 0.72*n.distance]
        if len(good) < 8: return None, len(good)
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        n_in = int(inliers.sum()) if inliers is not None else 0
        if H is None or n_in < 6: return None, n_in
        return H, n_in

    def _record_current(self, point_ref, quality):
        ex, ey, px_per_cm = self.ruler_unit
        delta = np.asarray(point_ref, dtype=float) - self.ref_object_point
        x_cm = float(np.dot(delta, ex) / px_per_cm)
        y_cm = float(np.dot(delta, ey) / px_per_cm)
        t = self.frame_idx / self.fps
        self.records.append((self.frame_idx, t, x_cm, y_cm, quality))
        self.last_valid_xy = (x_cm, y_cm)
        self.line_x.set_data([r[1] for r in self.records], [r[2] for r in self.records])
        self.line_y.set_data([r[1] for r in self.records], [r[3] for r in self.records])
        self.ax.relim(); self.ax.autoscale_view()
        self.plot_canvas.draw_idle()
        self.readout.set(f'X: {x_cm:+.2f} cm    Y: {y_cm:+.2f} cm')

    def process_next(self):
        if self.tracker is None or self.frame is None: return
        ok, box = self.tracker.update(self.frame)
        if not ok:
            self.set_status('Tracking lost. Pause and reselect the object, then continue.')
            self.playing = False
            return
        self.object_box = tuple(map(float, box))
        x,y,w,h = self.object_box
        point = np.array([x+w/2, y+h/2], dtype=float)
        if not USE_STABILISATION:
            self._record_current(point, 1.0)
            self.set_status(f'Tracking | {len(self.records)} samples')
            self.show_frame()
            return
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        H, inliers = self.estimate_camera_transform(gray)
        if H is None:
            self.set_status(f'Camera compensation uncertain ({inliers} inliers); frame skipped in plot.')
        else:
            # H maps reference-image coordinates into this frame. Invert it to
            # express the tracked current-frame point in reference coordinates.
            try:
                p = cv2.perspectiveTransform(point.astype(np.float32).reshape(1,1,2), np.linalg.inv(H)).reshape(2)
                self._record_current(p, inliers)
                self.set_status(f'Tracking | camera-motion inliers: {inliers} | {len(self.records)} samples')
            except np.linalg.LinAlgError:
                self.set_status('Camera transform singular; frame skipped.')
        self.show_frame()

    def toggle_play(self):
        if self.cap is None: return
        if self.tracker is None:
            messagebox.showinfo('Select object', 'Complete background selection, ruler calibration and object selection first.')
            return
        self.playing = not self.playing
        if self.playing: self._tick()

    def _tick(self):
        if not self.playing: return
        if self.frame_idx >= self.total-1:
            self.playing = False; return
        self.frame_idx += 1
        if not self.read_frame():
            self.playing = False; return
        self.process_next()
        if self.playing:
            delay = max(1, int(1000 / self.fps))
            self.root.after(delay, self._tick)

    def step_frame(self):
        if not self.cap: return
        self.playing = False
        if self.frame_idx < self.total-1:
            self.frame_idx += 1
            self.read_frame()
            if self.tracker is not None: self.process_next()

    def export_csv(self):
        if not self.records:
            messagebox.showinfo('No data', 'Track the object before exporting.'); return
        default = os.path.splitext(self.path or 'tracking')[0] + '_movement.csv'
        p = filedialog.asksaveasfilename(defaultextension='.csv', initialfile=os.path.basename(default), filetypes=[('CSV', '*.csv')])
        if not p: return
        with open(p, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['frame', 'time_s', 'x_displacement_cm', 'y_displacement_cm', 'camera_motion_inliers'])
            wr.writerows(self.records)
        self.set_status(f'Exported {len(self.records)} samples to {p}')

    def reset_analysis(self):
        self.playing = False
        self.tracker = self.object_box = None
        self.ref_gray = self.ref_kp = self.ref_desc = self.stab_mask = None
        self.ref_object_point = self.ruler_origin = self.ruler_unit = None
        self.records = []
        self.line_x.set_data([], []); self.line_y.set_data([], [])
        self.ax.relim(); self.ax.autoscale_view(); self.plot_canvas.draw_idle()
        self.readout.set('X: — cm    Y: — cm')
        if self.cap:
            self.frame_idx = 0; self.read_frame()
        self.set_status('Analysis reset. Start by selecting the static background region.')

    def close(self):
        self.playing = False
        if self.cap: self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = MotionAnalyser(root)
    root.mainloop()