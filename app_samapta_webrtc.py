import time
import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="SAMAPTA-AI Web (Kamera Pengguna)", layout="wide")


def calculate_angle(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
    cos_val = np.dot(ba, bc) / denom
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def is_valid_point(pt):
    return pt is not None and len(pt) >= 2 and np.all(np.array(pt[:2]) > 0)


def update_stable_stage(state, target_stage, condition_met, required_frames=2):
    if condition_met:
        if state["pending_stage"] == target_stage:
            state["pending_frames"] += 1
        else:
            state["pending_stage"] = target_stage
            state["pending_frames"] = 1

        if state["pending_frames"] >= required_frames and state["stage"] != target_stage:
            state["stage"] = target_stage
            state["pending_stage"] = None
            state["pending_frames"] = 0
            return True
    else:
        if state["pending_stage"] == target_stage:
            state["pending_stage"] = None
            state["pending_frames"] = 0
    return False


@st.cache_resource
def load_model():
    return YOLO("yolov8n-pose.pt")


def make_rep_state():
    return {
        "count": 0,
        "stage": "up",
        "pending_stage": None,
        "pending_frames": 0,
        "last_time": 0.0,
    }


class SamaptaProcessor(VideoProcessorBase):
    def __init__(self, model):
        self.model = model
        self.mode = "Sit-Up"
        self.gender = "M"
        self.clap_ratio_limit = 0.24
        self.timer_duration = 60.0

        self.is_running = False
        self.elapsed_sec = 0.0
        self.last_tick = None
        self.locked_track_id = None
        self.rep_state = make_rep_state()

        self.status_label = "SIAP"
        self.info_label = "-"

    def start(self):
        if self.elapsed_sec < self.timer_duration:
            self.is_running = True
            self.last_tick = time.time()

    def pause(self):
        self.is_running = False
        self.last_tick = None

    def reset(self):
        self.is_running = False
        self.elapsed_sec = 0.0
        self.last_tick = None
        self.locked_track_id = None
        self.rep_state = make_rep_state()
        self.status_label = "SIAP"
        self.info_label = "-"

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        now = time.time()

        if self.is_running:
            if self.last_tick is not None:
                self.elapsed_sec += now - self.last_tick
            self.last_tick = now

            if self.elapsed_sec >= self.timer_duration:
                self.elapsed_sec = self.timer_duration
                self.is_running = False
                self.last_tick = None
        else:
            self.last_tick = None

        remaining = max(0.0, self.timer_duration - self.elapsed_sec)
        time_up = remaining <= 0.0 and self.elapsed_sec >= self.timer_duration

        results = self.model.track(img, persist=True, verbose=False, conf=0.55)
        annotated = results[0].plot()

        # Pilih HANYA SATU orang (ID yang sudah dikunci atau bounding box terluas)
        selected_person = None
        if (
            results[0].boxes is not None
            and results[0].boxes.id is not None
            and results[0].keypoints is not None
        ):
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            keypoints = results[0].keypoints.xy.cpu().numpy()

            candidates = []
            for box, tid, kp in zip(boxes, track_ids, keypoints):
                x1, y1, x2, y2 = box
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                candidates.append((area, tid, box, kp))

            if candidates:
                locked = [c for c in candidates if c[1] == self.locked_track_id]
                if locked:
                    selected_person = locked[0]
                else:
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    selected_person = candidates[0]
                    self.locked_track_id = selected_person[1]

        status_label = "SIAP (Klik Mulai)"
        info_label = "-"
        box_color = (0, 200, 255)
        state = self.rep_state
        required_frames = 2
        cooldown_sec = 0.7

        if selected_person is not None:
            _, tid, box, kp = selected_person
            x1, y1, x2, y2 = map(int, box)
            box_h = max(1.0, float(y2 - y1))

            nose = kp[0]
            l_sh, r_sh = kp[5], kp[6]
            l_el, r_el = kp[7], kp[8]
            l_wr, r_wr = kp[9], kp[10]
            l_hip, r_hip = kp[11], kp[12]
            l_knee, r_knee = kp[13], kp[14]

            if time_up:
                status_label = "WAKTU HABIS"
                box_color = (0, 100, 255)
            elif not self.is_running:
                status_label = "DIJEDA"
                box_color = (0, 200, 255)
            else:
                if self.mode == "Sit-Up":
                    hands_clapped = False
                    if is_valid_point(l_wr) and is_valid_point(r_wr):
                        wrist_dist = float(np.linalg.norm(np.array(l_wr[:2]) - np.array(r_wr[:2])))
                        hands_clapped = wrist_dist <= (box_h * self.clap_ratio_limit)
                        info_label = "NEPUK" if hands_clapped else "BELUM NEPUK"
                    else:
                        info_label = "TANGAN KURANG JELAS"

                    if is_valid_point(l_sh) and is_valid_point(l_hip) and is_valid_point(l_knee):
                        sh, hip, knee = l_sh, l_hip, l_knee
                    elif is_valid_point(r_sh) and is_valid_point(r_hip) and is_valid_point(r_knee):
                        sh, hip, knee = r_sh, r_hip, r_knee
                    else:
                        sh = hip = knee = None

                    if sh is not None:
                        hip_angle = calculate_angle(sh, hip, knee)
                        down_cond = hip_angle >= (108 if self.gender == "M" else 100)
                        up_cond = hip_angle <= (55 if self.gender == "M" else 60)

                        if state["stage"] == "up":
                            update_stable_stage(state, "down", down_cond, required_frames)
                            status_label = "TURUN" if hands_clapped else "TURUN (BELUM NEPUK)"
                            box_color = (0, 255, 0) if hands_clapped else (0, 200, 255)
                        elif state["stage"] == "down":
                            if not hands_clapped:
                                state["pending_stage"] = None
                                state["pending_frames"] = 0
                                status_label = "NAIK TAPI BELUM NEPUK"
                                box_color = (0, 0, 255)
                            else:
                                status_label = "NEPUK VALID"
                                box_color = (0, 255, 0)
                                if update_stable_stage(state, "up", up_cond and hands_clapped, required_frames):
                                    if now - state["last_time"] >= cooldown_sec:
                                        state["count"] += 1
                                        state["last_time"] = now
                                        status_label = "SAH (+1)"

                elif self.mode == "Push-Up":
                    if is_valid_point(l_sh) and is_valid_point(l_el) and is_valid_point(l_wr):
                        sh, el, wr = l_sh, l_el, l_wr
                    elif is_valid_point(r_sh) and is_valid_point(r_el) and is_valid_point(r_wr):
                        sh, el, wr = r_sh, r_el, r_wr
                    else:
                        sh = el = wr = None

                    if sh is not None:
                        elbow_angle = calculate_angle(sh, el, wr)
                        info_label = f"Siku: {int(elbow_angle)} deg"
                        down_cond = elbow_angle <= (90 if self.gender == "M" else 100)
                        up_cond = elbow_angle >= 155

                        if state["stage"] == "up":
                            if update_stable_stage(state, "down", down_cond, required_frames):
                                status_label = "TURUN"
                            box_color = (0, 200, 255)
                        elif state["stage"] == "down":
                            status_label = "DORONG NAIK"
                            box_color = (0, 255, 0)
                            if update_stable_stage(state, "up", up_cond, required_frames):
                                if now - state["last_time"] >= cooldown_sec:
                                    state["count"] += 1
                                    state["last_time"] = now
                                    status_label = "SAH (+1)"

                elif self.mode in ("Pull-Up", "Chinning"):
                    if is_valid_point(l_sh) and is_valid_point(l_el) and is_valid_point(l_wr):
                        sh, el, wr = l_sh, l_el, l_wr
                    elif is_valid_point(r_sh) and is_valid_point(r_el) and is_valid_point(r_wr):
                        sh, el, wr = r_sh, r_el, r_wr
                    else:
                        sh = el = wr = None

                    if sh is not None:
                        elbow_angle = calculate_angle(sh, el, wr)
                        chin_above_hand = False
                        if is_valid_point(nose) and is_valid_point(l_wr) and is_valid_point(r_wr):
                            avg_wrist_y = (l_wr[1] + r_wr[1]) / 2.0
                            chin_above_hand = nose[1] <= (avg_wrist_y + box_h * 0.08)

                        info_label = f"Siku: {int(elbow_angle)} deg"
                        up_cond = (elbow_angle <= 85) and (chin_above_hand if self.mode == "Chinning" else True)
                        down_cond = elbow_angle >= 150

                        if state["stage"] == "down":
                            if update_stable_stage(state, "up", up_cond, required_frames):
                                status_label = "TARIK NAIK"
                            box_color = (0, 200, 255)
                        elif state["stage"] == "up":
                            status_label = "TURUN PENUH"
                            box_color = (0, 255, 0)
                            if update_stable_stage(state, "down", down_cond, required_frames):
                                if now - state["last_time"] >= cooldown_sec:
                                    state["count"] += 1
                                    state["last_time"] = now
                                    status_label = "SAH (+1)"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)
            cv2.putText(
                annotated,
                f"PESERTA #{tid} ({self.gender}) | {self.mode.upper()}: {state['count']} | {info_label}",
                (x1 + 5, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )

        mins = int(remaining) // 60
        secs = int(remaining) % 60
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 45), (25, 25, 25), -1)
        cv2.putText(
            annotated,
            f"WAKTU: {mins:02d}:{secs:02d} | {self.mode.upper()}: {state['count']} | {status_label}",
            (15, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255) if not time_up else (0, 80, 255),
            2,
        )

        self.status_label = status_label
        self.info_label = info_label
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.title("SAMAPTA-AI Web — Sit-Up, Push-Up, Pull-Up & Chinning")
st.caption("Setiap pengguna yang membuka halaman ini dapat memakai kamera perangkatnya sendiri.")

with st.sidebar:
    st.header("Kontrol Tes")
    mode = st.selectbox("Mode Latihan", ["Sit-Up", "Push-Up", "Pull-Up", "Chinning"], index=0)
    gender = st.selectbox("Gender", ["M", "F"], index=0)
    clap_ratio_limit = st.slider("Batas Jarak Nepuk Sit-Up", 0.15, 0.35, 0.24, 0.01)

model = load_model()

ctx = webrtc_streamer(
    key="samapta-webrtc",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=lambda: SamaptaProcessor(model),
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

if ctx.video_processor:
    ctx.video_processor.mode = mode
    ctx.video_processor.gender = gender
    ctx.video_processor.clap_ratio_limit = clap_ratio_limit

    with st.sidebar:
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Mulai", type="primary", use_container_width=True):
                ctx.video_processor.start()
        with c2:
            if st.button("Pause", use_container_width=True):
                ctx.video_processor.pause()
        with c3:
            if st.button("Reset", use_container_width=True):
                ctx.video_processor.reset()

    m1, m2, m3, m4 = st.columns(4)
    rem = max(0.0, ctx.video_processor.timer_duration - ctx.video_processor.elapsed_sec)
    m1.metric("Sisa Waktu", f"{int(rem)//60:02d}:{int(rem)%60:02d}")
    m2.metric(f"{mode} Sah", ctx.video_processor.rep_state["count"])
    m3.metric("Info Gerakan", ctx.video_processor.info_label)
    m4.metric("Status Sesi", ctx.video_processor.status_label)