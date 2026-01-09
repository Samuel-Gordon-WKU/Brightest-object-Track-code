import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv

class CylinderTrackerStereoROI:
    def __init__(self, video_path, calibration_file=None, calibration_factor=1.0):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Error opening video file: {video_path}")

        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        base_name = os.path.splitext(os.path.basename(video_path))[0]
        self.output_video = f"{base_name}_tracked.mp4"
        self.output_csv = f"{base_name}_tracking.csv"
        self.output_plot = f"{base_name}_motion.png"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(
            self.output_video, fourcc, self.fps,
            (self.frame_width, self.frame_height)
        )

        self.tracking_data = []  # (frame, X_real, Y_real)
        self.current_frame = 0
        self.calibration_factor = calibration_factor

        # Manual ROI placeholders
        self.roi_left = None
        self.roi_right = None
        self.initial_position = None
        self.last_valid_px = None  # temporal smoothing memory
        self.last_valid_roi = None
        self.last_valid_left = None
        self.last_valid_right = None

        # Calibration placeholders
        self.calibration_loaded = False
        self.calibration_data = {}

        if calibration_file and os.path.exists(calibration_file):
            data = np.load(calibration_file)
            self.mtxL = data["mtxL"]
            self.distL = data["distL"]
            self.mtxR = data["mtxR"]
            self.distR = data["distR"]
            self.R = data["R"]
            self.T = data["T"]
            # Convert baseline to meters if stored in mm
            B = np.abs(self.T[0,0])
            self.calibration_data["baseline_m"] = B if B < 10 else B/1000.0
            self.calibration_data["focal_length_px"] = self.mtxL[0,0]
            self.calibration_data["cx"] = self.mtxL[0,2]
            self.calibration_data["cy"] = self.mtxL[1,2]
            self.calibration_loaded = True
            print(f"Loaded calibration from {calibration_file}")

        print(
            f"Loaded video:\n  {video_path}\n  "
            f"{self.frame_width}×{self.frame_height} @ {self.fps:.2f} FPS\n  "
            f"Total frames: {self.total_frames}"
        )
        print(
            f"Output:\n  Video: {self.output_video}\n  "
            f"CSV: {self.output_csv}\n  Plot: {self.output_plot}"
        )

    # ----------------------------
    # ROI selection (manual)
    # ----------------------------
    def select_rois_manually(self):
        ret, frame = self.cap.read()
        if not ret:
            raise ValueError("Couldn't read first frame for ROI selection.")

        mid = self.frame_width // 2
        left_frame = frame[:, :mid]
        right_frame = frame[:, mid:]

        print("Select ROI for LEFT camera feed and press ENTER or SPACE.")
        self.roi_left = cv2.selectROI(
            "Select ROI (Left)", left_frame, showCrosshair=True, fromCenter=False
        )
        cv2.destroyWindow("Select ROI (Left)")

        print("Select ROI for RIGHT camera feed and press ENTER or SPACE.")
        self.roi_right = cv2.selectROI(
            "Select ROI (Right)", right_frame, showCrosshair=True, fromCenter=False
        )
        cv2.destroyWindow("Select ROI (Right)")

        # Reset video
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        print(f"Selected ROIs:\n  Left: {self.roi_left}\n  Right: {self.roi_right}")

    # ----------------------------
    # Cylinder detection (robust)
    # ----------------------------
    def detect_white_cylinder(self, frame, roi, roi_offset=(0, 0), min_area=300, roi_side='left'):
        x, y, w, h = map(int, roi)
        roi_frame = frame[y:y+h, x:x+w]
        if roi_frame.size == 0:
            return None

        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY, 21, -5)

        kernel = np.ones((3,3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        valid_contours = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > w*h*0.8:
                continue
            x_c, y_c, w_c, h_c = cv2.boundingRect(c)
            ratio = w_c/float(h_c)
            if 0.3 < ratio < 3.3:
                valid_contours.append(c)

        if not valid_contours:
            return None

        largest = max(valid_contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"]/M["m00"]) + x + roi_offset[0]
        cy = int(M["m01"]/M["m00"]) + y + roi_offset[1]

        # Temporal smoothing per side
        if roi_side=='left' and self.last_valid_left:
            alpha = 0.4
            cx = int(alpha*cx + (1-alpha)*self.last_valid_left[0])
            cy = int(alpha*cy + (1-alpha)*self.last_valid_left[1])
            self.last_valid_left = (cx, cy)
        elif roi_side=='right' and self.last_valid_right:
            alpha = 0.4
            cx = int(alpha*cx + (1-alpha)*self.last_valid_right[0])
            cy = int(alpha*cy + (1-alpha)*self.last_valid_right[1])
            self.last_valid_right = (cx, cy)
        else:
            if roi_side=='left':
                self.last_valid_left = (cx, cy)
            else:
                self.last_valid_right = (cx, cy)

        # Auto-recenter ROI with boundary clamp
        frame_h, frame_w = frame.shape[:2]
        new_x = max(0, min(frame_w - w, cx - w//2 - roi_offset[0]))
        new_y = max(0, min(frame_h - h, cy - h//2 - roi_offset[1]))
        self.last_valid_roi = (new_x, new_y, w, h)

        return (cx, cy)

    # ----------------------------
    # Pixel → world in meters
    # ----------------------------
    def pixel_to_world(self, left_px, right_px, y_px):
        if not self.calibration_loaded:
            return left_px * self.calibration_factor, y_px * self.calibration_factor

        disparity = right_px - left_px
        if abs(disparity) < 1.0:
            return float('nan'), float('nan')

        f = self.calibration_data.get("focal_length_px", 700.0)
        B = self.calibration_data.get("baseline_m", 0.06)
        cx = self.calibration_data.get("cx", self.frame_width/2)
        cy = self.calibration_data.get("cy", self.frame_height/2)

        Z = (f * B) / disparity
        X = (left_px - cx) * Z / f
        Y = (y_px - cy) * Z / f

        return X, Y

    # ----------------------------
    # Smooth helper
    # ----------------------------
    def smooth(self, data, window=5):
        if len(data) < window:
            return np.array(data)
        return np.convolve(data, np.ones(window)/window, mode='same')

    # ----------------------------
    # Main tracking loop
    # ----------------------------
    def run(self):
        if self.roi_left is None or self.roi_right is None:
            self.select_rois_manually()

        mid = self.frame_width//2
        delay = max(1,int(1000/self.fps))
        print("Tracking started... Press 'q' to stop early.")

        while True:
            ret, frame = self.cap.read()
            if not ret or self.current_frame >= self.total_frames-20:  # drop last 20 frames
                print("End of video or dropped last 20 frames.")
                break

            self.current_frame += 1
            left_frame = frame[:, :mid]
            right_frame = frame[:, mid:]

            if self.calibration_loaded:
                left_frame = cv2.undistort(left_frame, self.mtxL, self.distL)
                right_frame = cv2.undistort(right_frame, self.mtxR, self.distR)

            center_left = self.detect_white_cylinder(left_frame, self.roi_left, roi_offset=(0,0), roi_side='left')
            center_right = self.detect_white_cylinder(right_frame, self.roi_right, roi_offset=(mid,0), roi_side='right')

            # ------------------------
            # Stereo consistency (improved)
            # ------------------------
            if center_left is None or center_right is None:
                self.tracking_data.append((self.current_frame, None, None))
                continue

            roi_h = max(self.roi_left[3], self.roi_right[3])
            vertical_tolerance = max(15, 0.05 * roi_h)  # 15px minimum or 5% of ROI height
            if abs(center_left[1]-center_right[1]) > vertical_tolerance:
                self.tracking_data.append((self.current_frame, None, None))
                continue

            X_real, Y_real = self.pixel_to_world(
                center_left[0], center_right[0], (center_left[1]+center_right[1])//2
            )

            if self.initial_position is None:
                self.initial_position = (X_real, Y_real)

            self.tracking_data.append((self.current_frame, X_real, Y_real))

            # Draw ROIs and centroids
            cv2.rectangle(frame, (int(self.roi_left[0]), int(self.roi_left[1])),
                          (int(self.roi_left[0]+self.roi_left[2]), int(self.roi_left[1]+self.roi_left[3])),
                          (0,255,0),2)
            cv2.rectangle(frame, (int(self.roi_right[0]+mid), int(self.roi_right[1])),
                          (int(self.roi_right[0]+self.roi_right[2]+mid), int(self.roi_right[1]+self.roi_right[3])),
                          (255,0,0),2)
            cv2.circle(frame, (int(center_left[0]), int(center_left[1])), 6, (0,0,255), -1)
            cv2.circle(frame, (int(center_right[0]), int(center_right[1])), 6, (255,255,0), -1)
            combined_cx = (center_left[0]+center_right[0])//2
            combined_cy = (center_left[1]+center_right[1])//2
            cv2.circle(frame, (combined_cx, combined_cy), 6, (0,255,255), -1)

            cv2.putText(frame, f"Frame: {self.current_frame}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
            self.out.write(frame)
            cv2.imshow("Tracking", frame)
            if cv2.waitKey(delay) & 0xFF in [ord('q'),27]:
                print("Stopped by user.")
                break

        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()

    # ----------------------------
    # Analyze motion
    # ----------------------------
    def analyze_motion(self):
        valid_data = [(f,X,Y) for f,X,Y in self.tracking_data if X is not None]
        if not valid_data:
            print("No motion data.")
            return

        frames, X_real, Y_real = zip(*valid_data)
        X_real = np.array(X_real)-X_real[0]
        Y_real = np.array(Y_real)-Y_real[0]

        # Drop last 20 frames
        if len(frames) > 20:
            frames = frames[:-20]
            X_real = X_real[:-20]
            Y_real = Y_real[:-20]

        time_arr = np.array(frames)/self.fps

        X_smooth = self.smooth(X_real)
        Y_smooth = self.smooth(Y_real)

        Vx = np.gradient(X_smooth,1/self.fps)
        Vy = np.gradient(Y_smooth,1/self.fps)
        Ax = np.gradient(Vx,1/self.fps)
        Ay = np.gradient(Vy,1/self.fps)

        fig, axs = plt.subplots(3,1,figsize=(10,10),sharex=True)
        axs[0].scatter(time_arr,X_smooth,label="X",color="blue",s=10)
        axs[0].scatter(time_arr,Y_smooth,label="Y",color="red",s=10)
        axs[0].set_ylabel("Position (m)"); axs[0].legend(); axs[0].grid(True)

        axs[1].scatter(time_arr,Vx,label="Vx",color="blue",s=10)
        axs[1].scatter(time_arr,Vy,label="Vy",color="red",s=10)
        axs[1].set_ylabel("Velocity (m/s)"); axs[1].legend(); axs[1].grid(True)

        axs[2].scatter(time_arr,Ax,label="Ax",color="blue",s=10)
        axs[2].scatter(time_arr,Ay,label="Ay",color="red",s=10)
        axs[2].set_ylabel("Acceleration (m/s²)"); axs[2].set_xlabel("Time (s)"); axs[2].legend(); axs[2].grid(True)

        plt.suptitle("Cylinder Motion Analysis")
        plt.savefig(self.output_plot)
        plt.show()

        print(f"X displacement: {X_real.min():.3f} m → {X_real.max():.3f} m")
        print(f"Y displacement: {Y_real.min():.3f} m → {Y_real.max():.3f} m")

    # ----------------------------
    # Save tracking CSV
    # ----------------------------
    def save_tracking_data(self):
        if not self.tracking_data:
            return

        valid_rows = [(f,X,Y) for f,X,Y in self.tracking_data if X is not None]
        if not valid_rows:
            return

        frames, X_real, Y_real = zip(*valid_rows)
        X_real = np.array(X_real)-X_real[0]
        Y_real = np.array(Y_real)-Y_real[0]

        # Drop last 20 frames
        if len(frames) > 20:
            frames = frames[:-20]
            X_real = X_real[:-20]
            Y_real = Y_real[:-20]

        X_smooth = self.smooth(X_real)
        Y_smooth = self.smooth(Y_real)
        Vx = np.gradient(X_smooth,1/self.fps)
        Vy = np.gradient(Y_smooth,1/self.fps)
        Ax = np.gradient(Vx,1/self.fps)
        Ay = np.gradient(Vy,1/self.fps)

        with open(self.output_csv,"w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Frame","X_m","Y_m","X_disp_m","Y_disp_m","Vx_m_s","Vy_m_s","Ax_m_s2","Ay_m_s2"])
            for i in range(len(frames)):
                writer.writerow([frames[i],X_real[i],Y_real[i],
                                 X_smooth[i],Y_smooth[i],
                                 Vx[i],Vy[i],Ax[i],Ay[i]])
        print(f"Tracking data saved → {self.output_csv}")

def main():
    video_path = "Karo1.mp4"
    calibration_file = "stereo_calibration_data.npz"
    tracker = CylinderTrackerStereoROI(video_path, calibration_file=calibration_file)
    tracker.run()
    tracker.analyze_motion()
    tracker.save_tracking_data()

if __name__=="__main__":
    main()
