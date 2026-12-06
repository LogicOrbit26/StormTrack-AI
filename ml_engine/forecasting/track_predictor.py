"""
CycloneAI - 24-Hour Trajectory & Intensity Forecasting Engine
-------------------------------------------------------------
Predicts the next 4 six-hourly track points (+6h, +12h, +18h, +24h) from
recent observed cyclone positions, translational velocity, steering curvature,
and environmental wind/pressure tendencies.
"""

from __future__ import annotations

import math
from typing import Any


def _estimate_stage(wind_kmh: float, prev_wind_kmh: float) -> str:
    """Infer lifecycle stage from wind speed and 6h tendency."""
    delta = wind_kmh - prev_wind_kmh
    if delta < -8:
        return "Weakening"
    if wind_kmh < 55:
        return "Formation"
    if wind_kmh < 90:
        return "Developing"
    if delta >= 10 and wind_kmh < 185:
        return "Intensifying"
    return "Mature"


class CycloneTrajectoryModel:
    """
    Physics-informed kinematic + damped-acceleration trajectory predictor.
    Uses the last 3 observed track points to estimate:
      1. Current translational velocity vector (dLat/dt, dLon/dt)
      2. Recurvature acceleration ( Coriolis / subtropical ridge turn )
      3. Intensity trend (wind speed & central pressure evolution)
    """

    def __init__(self, forecast_steps: int = 4, step_hours: int = 6):
        self.forecast_steps = forecast_steps
        self.step_hours = step_hours
        self.model_name = "StormTrack-Kinematic-v1"

    def predict_next_24h(
        self,
        observed_points: list[tuple[int, float, float, float, float, str]],
    ) -> list[tuple[int, float, float, int, int, str]]:
        """
        Input:
            observed_points: list of (hour, lat, lon, wind_kmh, pressure_hpa, stage)
        Returns:
            list of 4 predicted tuples in the exact same schema for +6h..+24h.
        """
        if len(observed_points) < 2:
            raise ValueError("At least 2 observed points are required to forecast trajectory.")

        p_last = observed_points[-1]
        p_prev = observed_points[-2]

        dt1 = max(p_last[0] - p_prev[0], 1)
        v_lat = (p_last[1] - p_prev[1]) / dt1  # deg/hour
        v_lon = (p_last[2] - p_prev[2]) / dt1  # deg/hour
        v_wind = (p_last[3] - p_prev[3]) / dt1
        v_pres = (p_last[4] - p_prev[4]) / dt1

        # Second-order curvature (steering turn) if >= 3 points exist
        if len(observed_points) >= 3:
            p_prev2 = observed_points[-3]
            dt0 = max(p_prev[0] - p_prev2[0], 1)
            v_lat_0 = (p_prev[1] - p_prev2[1]) / dt0
            v_lon_0 = (p_prev[2] - p_prev2[2]) / dt0
            avg_dt = 0.5 * (dt1 + dt0)
            a_lat = (v_lat - v_lat_0) / avg_dt
            a_lon = (v_lon - v_lon_0) / avg_dt
        else:
            a_lat, a_lon = 0.0, 0.0

        cur_hour = p_last[0]
        cur_lat = p_last[1]
        cur_lon = p_last[2]
        cur_wind = float(p_last[3])
        cur_pres = float(p_last[4])

        predictions: list[tuple[int, float, float, int, int, str]] = []

        for step in range(1, self.forecast_steps + 1):
            dt = self.step_hours
            cur_hour += dt

            # Damped acceleration prevents wild divergence over 24 hours
            damping = 0.65 ** step
            v_lat = v_lat + a_lat * dt * damping
            v_lon = v_lon + a_lon * dt * damping

            # Slight poleward beta-drift typical in North Indian Ocean
            cur_lat = round(cur_lat + v_lat * dt + 0.015 * step, 2)
            cur_lon = round(cur_lon + v_lon * dt, 2)

            # Damped intensity evolution (storms gradually weaken near/after peak)
            prev_wind = cur_wind
            wind_damping = 0.70 ** step
            cur_wind = max(35.0, min(260.0, cur_wind + v_wind * dt * wind_damping - 1.5 * step))
            cur_pres = max(905.0, min(1008.0, cur_pres + v_pres * dt * wind_damping + 1.2 * step))

            stage = _estimate_stage(cur_wind, prev_wind)
            predictions.append((
                cur_hour,
                cur_lat,
                cur_lon,
                int(round(cur_wind)),
                int(round(cur_pres)),
                stage,
            ))

        return predictions


# Singleton instance ready to import in backend/main.py
trajectory_model = CycloneTrajectoryModel(forecast_steps=4, step_hours=6)