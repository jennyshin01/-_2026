"""
main.py - 웹캠 기반 운동 서비스 메인 실행 파일
pose_tracker + 운동 모듈(squat 등) 통합 예시
"""

import cv2
import time
import mediapipe as mp

from exercises.squat import SquatAnalyzer

# ── MediaPipe Tasks API 설정 ────────────────────────────────────────────────
latest_result = None

def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


def main():
    global latest_result

    model_path = "pose_landmarker_heavy.task"

    BaseOptions          = mp.tasks.BaseOptions
    PoseLandmarker       = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode    = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_poses=1,
        result_callback=result_callback,
    )

    # ── 운동 분석기 초기화 ───────────────────────────────────────────────
    analyzer = SquatAnalyzer()

    cap        = cv2.VideoCapture(0)
    start_time = time.time()

    with PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("웹캠 영상을 가져올 수 없습니다.")
                break

            frame = cv2.flip(frame, 1)  # 좌우 반전 (거울 모드)

            rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp  = int((time.time() - start_time) * 1000)
            landmarker.detect_async(mp_image, timestamp)

            # ── 스쿼트 분석 & 시각화 ─────────────────────────────────────
            landmarks = None
            if latest_result and latest_result.pose_landmarks:
                landmarks = latest_result.pose_landmarks[0]

            result = analyzer.analyze(landmarks)
            frame  = analyzer.draw_feedback(frame, landmarks, result)

            cv2.imshow("Squat Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):   # r키로 카운트 리셋
                analyzer.reset()
                print("카운트 초기화")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
