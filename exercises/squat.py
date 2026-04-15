"""
squat.py - 스쿼트 분석 모듈
MediaPipe Tasks API (PoseLandmarker) 기반
관절 각도 수학적 계산으로 자세 판별 (별도 모델 학습 없음)
"""

import cv2
import numpy as np
import math


# ── MediaPipe Pose 랜드마크 인덱스 ──────────────────────────────────────────
class LM:
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP       = 23
    RIGHT_HIP      = 24
    LEFT_KNEE      = 25
    RIGHT_KNEE     = 26
    LEFT_ANKLE     = 27
    RIGHT_ANKLE    = 28
    LEFT_HEEL      = 29
    RIGHT_HEEL     = 30
    LEFT_FOOT      = 31
    RIGHT_FOOT     = 32


# ── 색상 상수 ──────────────────────────────────────────────────────────────
GREEN = (0, 255, 0)
RED   = (0, 0, 255)
WHITE = (255, 255, 255)
GRAY  = (180, 180, 180)
YELLOW = (0, 215, 255)


# ── 스쿼트 판정 기준값 ──────────────────────────────────────────────────────
SQUAT_DOWN_ANGLE   = 100   # 이 각도 이하면 '내려간 상태'로 판정 (무릎 각도)
SQUAT_UP_ANGLE     = 160   # 이 각도 이상이면 '선 상태'로 판정
BACK_LEAN_LIMIT    = 45    # 상체 앞쏠림 허용 최대 각도 (수직 기준)
KNEE_OVER_TOE_RATIO = 0.15 # 무릎이 발끝을 넘는 허용 비율 (정규화 좌표 기준)


class SquatAnalyzer:
    """
    스쿼트 자세 분석 클래스

    사용법:
        analyzer = SquatAnalyzer()
        result = analyzer.analyze(landmarks)
        frame  = analyzer.draw_feedback(frame, landmarks, result)
    """

    def __init__(self):
        self.rep_count     = 0         # 완벽한 동작 횟수
        self.phase         = "standing" # 현재 단계: standing / descending / bottom
        self._went_down    = False      # 이번 rep에서 충분히 내려갔는지
        self._errors_at_bottom = []     # 바닥 자세에서 발생한 오류 목록

    # ── 공개 메서드 ────────────────────────────────────────────────────────

    def analyze(self, landmarks) -> dict:
        """
        랜드마크를 받아 자세를 분석하고 결과 딕셔너리를 반환합니다.

        Args:
            landmarks: PoseLandmarkerResult.pose_landmarks[0]
                       (NormalizedLandmark 리스트)

        Returns:
            {
              "rep_count"    : int,       # 누적 횟수
              "phase"        : str,       # standing / descending / bottom
              "is_correct"   : bool,      # 현재 자세 정상 여부
              "errors"       : list[str], # 오류 메시지 목록
              "knee_angle"   : float,     # 무릎 각도 (도)
              "back_angle"   : float,     # 상체 기울기 각도 (도)
              "joint_colors" : dict,      # 각 관절 색상
            }
        """
        if landmarks is None:
            return self._empty_result()

        pts = self._extract_points(landmarks)
        if pts is None:
            return self._empty_result()

        # 각도 계산
        left_knee_angle  = self._calc_angle(pts["l_hip"],  pts["l_knee"],  pts["l_ankle"])
        right_knee_angle = self._calc_angle(pts["r_hip"],  pts["r_knee"],  pts["r_ankle"])
        knee_angle = (left_knee_angle + right_knee_angle) / 2

        back_angle = self._calc_back_angle(pts["l_shoulder"], pts["r_shoulder"],
                                            pts["l_hip"],      pts["r_hip"])

        # 오류 감지
        errors = []
        errors += self._check_knee_angle(knee_angle)
        errors += self._check_back_lean(back_angle)
        errors += self._check_knee_over_toe(pts)

        is_correct = len(errors) == 0

        # 단계 & 횟수 업데이트
        self._update_phase_and_count(knee_angle, is_correct, errors)

        # 관절 색상 결정
        joint_colors = self._get_joint_colors(is_correct, errors, pts)

        return {
            "rep_count"   : self.rep_count,
            "phase"       : self.phase,
            "is_correct"  : is_correct,
            "errors"      : errors,
            "knee_angle"  : round(knee_angle, 1),
            "back_angle"  : round(back_angle, 1),
            "joint_colors": joint_colors,
        }

    def draw_feedback(self, frame, landmarks, result: dict) -> np.ndarray:
        """
        분석 결과를 프레임에 시각화합니다.

        Args:
            frame    : OpenCV BGR 프레임 (numpy array)
            landmarks: PoseLandmarkerResult.pose_landmarks[0]
            result   : analyze()의 반환값

        Returns:
            시각화가 추가된 BGR 프레임
        """
        h, w = frame.shape[:2]

        if landmarks is not None:
            pts_px = self._extract_points_px(landmarks, w, h)
            if pts_px:
                self._draw_skeleton(frame, pts_px, result["joint_colors"])

        self._draw_hud(frame, result)
        return frame

    def reset(self):
        """카운트 및 상태 초기화"""
        self.rep_count  = 0
        self.phase      = "standing"
        self._went_down = False
        self._errors_at_bottom = []

    # ── 각도 계산 ──────────────────────────────────────────────────────────

    @staticmethod
    def _calc_angle(a, b, c) -> float:
        """
        세 점 a-b-c의 b를 꼭짓점으로 하는 각도 계산 (도)
        a, b, c: (x, y) 정규화 좌표
        """
        ax, ay = a[0] - b[0], a[1] - b[1]
        cx, cy = c[0] - b[0], c[1] - b[1]
        dot    = ax * cx + ay * cy
        mag_a  = math.hypot(ax, ay)
        mag_c  = math.hypot(cx, cy)
        if mag_a * mag_c == 0:
            return 0.0
        cos_val = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
        return math.degrees(math.acos(cos_val))

    @staticmethod
    def _calc_back_angle(l_shoulder, r_shoulder, l_hip, r_hip) -> float:
        """
        상체 기울기: 어깨 중점 → 엉덩이 중점 벡터와 수직선의 각도 (도)
        값이 클수록 앞으로 많이 기울어짐
        """
        shoulder_mid = ((l_shoulder[0] + r_shoulder[0]) / 2,
                        (l_shoulder[1] + r_shoulder[1]) / 2)
        hip_mid      = ((l_hip[0] + r_hip[0]) / 2,
                        (l_hip[1] + r_hip[1]) / 2)
        dx = shoulder_mid[0] - hip_mid[0]
        dy = shoulder_mid[1] - hip_mid[1]  # y축: 위로 갈수록 작아짐
        # 수직(위 방향) 벡터 (0, -1) 과의 각도
        angle = math.degrees(math.atan2(abs(dx), abs(dy)))
        return angle

    # ── 자세 오류 체크 ─────────────────────────────────────────────────────

    def _check_knee_angle(self, knee_angle: float) -> list:
        """스쿼트 깊이 체크: 내려가는 중인데 너무 얕으면 안내"""
        # 내려가는 도중에만 체크 (올라올 때는 제외)
        if self.phase == "descending" and knee_angle > SQUAT_DOWN_ANGLE + 10:
            return ["더 깊이 내려가세요"]
        return []

    def _check_back_lean(self, back_angle: float) -> list:
        if back_angle > BACK_LEAN_LIMIT:
            return ["허리가 너무 앞으로 기울었습니다"]
        return []

    def _check_knee_over_toe(self, pts: dict) -> list:
        """무릎이 발끝을 과도하게 넘어가는지 체크"""
        errors = []
        for side in [("l_knee", "l_foot"), ("r_knee", "r_foot")]:
            knee_x = pts[side[0]][0]
            foot_x = pts[side[1]][0]
            # 정면 촬영 기준: x 좌표 차이로 판단
            if abs(knee_x - foot_x) > KNEE_OVER_TOE_RATIO:
                errors.append("무릎이 발끝을 너무 넘어갑니다")
                break
        return errors

    # ── 단계 및 횟수 관리 ─────────────────────────────────────────────────

    def _update_phase_and_count(self, knee_angle: float, is_correct: bool, errors: list):
        """
        스쿼트 사이클: standing → descending → bottom → standing (카운트)
        완벽한 동작(바닥에서 오류 없음)만 카운트
        """
        if knee_angle <= SQUAT_DOWN_ANGLE:
            # 충분히 내려간 상태
            if self.phase != "bottom":
                self._went_down = True
                self._errors_at_bottom = list(errors)
            self.phase = "bottom"

        elif knee_angle >= SQUAT_UP_ANGLE:
            if self._went_down:
                # 올라왔고, 바닥에서 오류가 없었으면 카운트
                if len(self._errors_at_bottom) == 0:
                    self.rep_count += 1
                self._went_down = False
                self._errors_at_bottom = []
            self.phase = "standing"

        else:
            # 중간 구간
            if self.phase == "standing":
                self.phase = "descending"
            elif self.phase == "bottom":
                self.phase = "descending"  # 올라오는 중

    # ── 시각화 헬퍼 ───────────────────────────────────────────────────────

    def _get_joint_colors(self, is_correct: bool, errors: list, pts: dict) -> dict:
        """오류 유형에 따라 관절별 색상 반환"""
        base = GREEN if is_correct else RED

        colors = {
            "l_knee": base, "r_knee": base,
            "l_hip":  base, "r_hip":  base,
            "l_ankle": base, "r_ankle": base,
            "l_shoulder": base, "r_shoulder": base,
            "spine": base,
        }

        for err in errors:
            if "허리" in err:
                colors["spine"]      = RED
                colors["l_shoulder"] = RED
                colors["r_shoulder"] = RED
            if "무릎이 발끝" in err:
                colors["l_knee"] = RED
                colors["r_knee"] = RED

        return colors

    def _draw_skeleton(self, frame, pts_px: dict, joint_colors: dict):
        """관절 및 뼈대를 프레임에 그립니다"""
        # 연결선 정의 (start_key, end_key, color_key)
        connections = [
            ("l_shoulder", "r_shoulder", "l_shoulder"),
            ("l_shoulder", "l_hip",      "spine"),
            ("r_shoulder", "r_hip",      "spine"),
            ("l_hip",      "r_hip",      "l_hip"),
            ("l_hip",      "l_knee",     "l_knee"),
            ("r_hip",      "r_knee",     "r_knee"),
            ("l_knee",     "l_ankle",    "l_knee"),
            ("r_knee",     "r_ankle",    "r_knee"),
        ]

        for (a, b, color_key) in connections:
            if a in pts_px and b in pts_px:
                color = joint_colors.get(color_key, GRAY)
                cv2.line(frame, pts_px[a], pts_px[b], color, 3)

        # 관절 원
        for key, pt in pts_px.items():
            color = joint_colors.get(key, GRAY)
            cv2.circle(frame, pt, 8, color, -1)
            cv2.circle(frame, pt, 8, WHITE, 1)

    def _draw_hud(self, frame, result: dict):
        """HUD (횟수, 단계, 오류 메시지) 표시"""
        h, w = frame.shape[:2]

        # 반투명 좌측 패널
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (280, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # 횟수
        cv2.putText(frame, f"Reps: {result['rep_count']}",
                    (15, 45), cv2.FONT_HERSHEY_DUPLEX, 1.4, YELLOW, 2)

        # 단계
        phase_ko = {"standing": "준비", "descending": "내려가는 중", "bottom": "바닥"}.get(
            result["phase"], result["phase"])
        cv2.putText(frame, f"Phase: {phase_ko}",
                    (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1)

        # 무릎 각도
        cv2.putText(frame, f"Knee: {result['knee_angle']}",
                    (15, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 1)

        # 자세 판정
        status_color = GREEN if result["is_correct"] else RED
        status_text  = "GOOD" if result["is_correct"] else "FIX POSE"
        cv2.putText(frame, status_text,
                    (15, 145), cv2.FONT_HERSHEY_DUPLEX, 0.9, status_color, 2)

        # 오류 메시지
        for i, err in enumerate(result["errors"][:3]):
            cv2.putText(frame, f"! {err}",
                        (10, h - 30 - i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)

    # ── 유틸리티 ──────────────────────────────────────────────────────────

    @staticmethod
    def _extract_points(landmarks) -> dict | None:
        """정규화 좌표 추출 (NormalizedLandmark 리스트 → dict)"""
        try:
            def lm(idx):
                return (landmarks[idx].x, landmarks[idx].y)

            return {
                "l_shoulder": lm(LM.LEFT_SHOULDER),
                "r_shoulder": lm(LM.RIGHT_SHOULDER),
                "l_hip"     : lm(LM.LEFT_HIP),
                "r_hip"     : lm(LM.RIGHT_HIP),
                "l_knee"    : lm(LM.LEFT_KNEE),
                "r_knee"    : lm(LM.RIGHT_KNEE),
                "l_ankle"   : lm(LM.LEFT_ANKLE),
                "r_ankle"   : lm(LM.RIGHT_ANKLE),
                "l_foot"    : lm(LM.LEFT_FOOT),
                "r_foot"    : lm(LM.RIGHT_FOOT),
            }
        except (IndexError, AttributeError):
            return None

    @staticmethod
    def _extract_points_px(landmarks, w: int, h: int) -> dict:
        """픽셀 좌표 추출 (draw용)"""
        try:
            def lm_px(idx):
                return (int(landmarks[idx].x * w), int(landmarks[idx].y * h))

            return {
                "l_shoulder": lm_px(LM.LEFT_SHOULDER),
                "r_shoulder": lm_px(LM.RIGHT_SHOULDER),
                "l_hip"     : lm_px(LM.LEFT_HIP),
                "r_hip"     : lm_px(LM.RIGHT_HIP),
                "l_knee"    : lm_px(LM.LEFT_KNEE),
                "r_knee"    : lm_px(LM.RIGHT_KNEE),
                "l_ankle"   : lm_px(LM.LEFT_ANKLE),
                "r_ankle"   : lm_px(LM.RIGHT_ANKLE),
            }
        except (IndexError, AttributeError):
            return {}

    @staticmethod
    def _empty_result() -> dict:
        return {
            "rep_count"   : 0,
            "phase"       : "standing",
            "is_correct"  : False,
            "errors"      : ["포즈를 감지할 수 없습니다"],
            "knee_angle"  : 0.0,
            "back_angle"  : 0.0,
            "joint_colors": {},
        }
