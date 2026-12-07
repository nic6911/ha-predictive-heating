"""DataUpdateCoordinator: the predictive control loop."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
import logging

import numpy as np

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from . import climate_io
from .const import (
    BUFFER_DAYS,
    CO2_BASELINE,
    CO2_SCALE,
    COAST_HYSTERESIS,
    CONF_CLIMATE_ENTITY,
    CONF_CO2_ENTITY,
    CONF_CO2_OPTIMIZE,
    CONF_COMFORT_MAX,
    CONF_COMFORT_MIN,
    CONF_COMFORT_TARGET,
    CONF_HORIZON_HOURS,
    CONF_IRRADIANCE_SENSOR,
    CONF_MODE,
    CONF_OUTDOOR_SENSOR,
    CONF_PRICE_ENTITY,
    CONF_PRICE_OPTIMIZE,
    CONF_STEP_MINUTES,
    CONF_TEMP_SENSOR,
    CONF_UPDATE_INTERVAL,
    CONF_VENTILATION_SENSOR,
    CONF_WEATHER_ENTITY,
    CONF_ZONE_ENABLED,
    CONF_ZONE_ID,
    CONF_ZONE_MODE,
    CONF_ZONES,
    DEFAULT_COMFORT_MAX,
    DEFAULT_COMFORT_MIN,
    DEFAULT_COMFORT_TARGET,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_MODE,
    DEFAULT_STEP_MINUTES,
    DEFAULT_UPDATE_INTERVAL,
    DISTURBANCE_DROP_MIN,
    DISTURBANCE_DROP_SIGMA,
    DISTURBANCE_HOLD,
    DOMAIN,
    FIT_RMSE_AUTONOMY_THRESHOLD,
    HBIAS_ALPHA,
    MAX_SAMPLE_JUMP,
    MIN_REFIT_SAMPLES,
    MODE_WEIGHTS,
    OUTLIER_ABS_CAP,
    REFIT_INTERVAL_HOURS,
    SETPOINT_READBACK_TOLERANCE,
    ZONE_MODE_ADVISORY,
)
from .control import mpc
from .forecast import (
    async_get_co2_forecast,
    async_get_price_forecast,
    async_get_weather_forecast,
    solar_proxy,
)
from .models.identification import batch_fit_auto
from .models.rc_model_3r2c import RCModel3R2C
from .models.residual_tracker import ResidualTracker
from .storage import ModelStore

_LOGGER = logging.getLogger(__name__)

SAVE_EVERY = 8


def recommended_setpoint(
    indoor: float,
    comfort_min: float,
    comfort_target: float,
    comfort_max: float,
    u0: float,
    coasting: bool,
) -> float:
    """Setpoint to write this cycle.

    While coasting the heating is fully off (``comfort_min``). Otherwise track
    the target: never hold above the current temperature (let free gains cool
    the room) and add the MPC's near-term heat demand when heating is needed.
    """
    if coasting:
        return comfort_min
    base = min(indoor, comfort_target)
    return max(comfort_min, min(comfort_max, base + u0))


def update_coasting(coasting: bool, free_float, comfort_max: float) -> bool:
    """Latch the coasting state with asymmetric thresholds.

    Enter only when the whole free-float horizon stays ``COAST_HYSTERESIS`` above
    the comfort maximum; leave only when it drops ``COAST_HYSTERESIS`` below it.
    This stops the recommendation churning between ``comfort_min`` and the
    target every cycle, which also caused needless writes and overrides.
    """
    values = np.asarray(free_float, dtype=float)
    if len(values) == 0:
        return False
    if coasting:
        return bool(float(np.min(values)) >= comfort_max - COAST_HYSTERESIS)
    return bool(np.all(values >= comfort_max + COAST_HYSTERESIS))


@dataclass
class ZoneResult:
    """Published per-zone state consumed by entities."""

    zone_id: str
    name: str
    enabled: bool
    indoor: float | None = None
    current_setpoint: float | None = None
    recommended_setpoint: float | None = None
    predicted_temperature: float | None = None
    has_authority: bool = True
    manual_override: bool = False
    applied: bool = False
    advisory: bool = False
    fit_rmse: float | None = None
    estimated_savings: float | None = None
    baseline_heat_demand: float | None = None
    planned_heat_demand: float | None = None
    disturbance: bool = False
    prediction_error: float | None = None
    applied_setpoint: float | None = None
    override_remaining_min: float | None = None
    setpoint_in_sync: bool | None = None
    k_vent: float | None = None
    forecast: list[dict] = field(default_factory=list)
    horizon_hours: float | None = None
    step_minutes: int | None = None


@dataclass
class _ZoneCore:
    """Internal learning/runtime state for one zone."""

    config: dict
    residual_tracker: ResidualTracker
    runtime: climate_io.ZoneRuntime
    last_obs: dict | None = None
    extra: dict = field(default_factory=dict)
    disturbance_until: object | None = None
    hold_setpoint: float | None = None
    model: RCModel3R2C | None = None
    buffer: list = field(default_factory=list)
    coasting: bool = False
    hourly_bias: np.ndarray = field(default_factory=lambda: np.zeros(24))
    tw: float = 0.0
    last_buffer_obs: dict | None = None


class PredictiveHeatingCoordinator(DataUpdateCoordinator):
    """Coordinates forecasting, learning and predictive setpoint control."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, store: ModelStore) -> None:
        self.entry = entry
        self.store = store
        self._zones: dict[str, _ZoneCore] = {}
        self.overrides: dict[str, dict] = dict(store.get_overrides())
        self.mode_override: str | None = store.get_mode_override()
        self.global_comfort: dict = {
            CONF_COMFORT_MIN: DEFAULT_COMFORT_MIN,
            CONF_COMFORT_TARGET: DEFAULT_COMFORT_TARGET,
            CONF_COMFORT_MAX: DEFAULT_COMFORT_MAX,
            **store.get_global_comfort(),
        }
        self._save_pending = False
        self._cycle = 0
        interval = self._global(CONF_UPDATE_INTERVAL, DEFAULT_UPDATE_INTERVAL)
        self._refit_cycles = max(1, int(round(REFIT_INTERVAL_HOURS * 60 / interval)))
        super().__init__(
            hass,
            _LOGGER,
            name=DOMAIN,
            update_interval=timedelta(minutes=interval),
        )

    # ----------------------------------------------------------------- config
    def _global(self, key: str, default=None):
        return {**self.entry.data, **self.entry.options}.get(key, default)

    def _zone_configs(self) -> list[dict]:
        merged = {**self.entry.data, **self.entry.options}
        return list(merged.get(CONF_ZONES, []))

    @property
    def horizon_steps(self) -> int:
        hours = self._global(CONF_HORIZON_HOURS, DEFAULT_HORIZON_HOURS)
        step = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        return max(1, int(round(hours * 60 / step)))

    # ------------------------------------------------------------- bootstrap
    def init_zones(self) -> None:
        """Initialise learning state, loading any persisted models."""
        self._zones = {}
        for cfg in self._zone_configs():
            zone_id = cfg[CONF_ZONE_ID]
            model = self.store.get_model(zone_id)
            init_scale = model.rmse if (model is not None and model.rmse is not None) else 0.1
            self._zones[zone_id] = _ZoneCore(
                config=cfg,
                residual_tracker=ResidualTracker(init_scale=init_scale),
                runtime=climate_io.ZoneRuntime(zone_id=zone_id),
                model=model,
                buffer=[list(row) for row in self.store.get_buffer(zone_id)],
                hourly_bias=model.hourly_bias.copy() if (model is not None and model.hourly_bias is not None) else np.zeros(24),
                tw=model.tw if (model is not None and hasattr(model, 'tw')) else 0.0,
            )

    def zone_param(self, zone_id: str, key: str, default):
        override = self.overrides.get(zone_id, {})
        if key in override:
            return override[key]
        for cfg in self._zone_configs():
            if cfg.get(CONF_ZONE_ID) == zone_id and key in cfg:
                return cfg[key]
        if key in self.global_comfort:
            return self.global_comfort[key]
        return default

    def set_zone_override(self, zone_id: str, key: str, value) -> None:
        self.overrides.setdefault(zone_id, {})[key] = value
        self._mark_dirty()

    def global_comfort_value(self, key: str):
        return self.global_comfort.get(key)

    def set_global_comfort(self, key: str, value: float) -> None:
        """Set a comfort bound globally and push it to every configured zone.

        Individual zones can still be adjusted afterwards; their override simply
        wins until the next ``set_global_comfort`` call.
        """
        value = float(value)
        self.global_comfort[key] = value
        self.store.set_global_comfort(self.global_comfort)
        for cfg in self._zone_configs():
            self.overrides.setdefault(cfg[CONF_ZONE_ID], {})[key] = value
        self._mark_dirty()

    def set_mode_override(self, mode: str | None) -> None:
        self.mode_override = mode
        self.store.set_mode_override(mode)
        self._mark_dirty()

    def set_master_enabled(self, enabled: bool) -> None:
        self.hass.data.setdefault(DOMAIN, {})["master_enabled"] = bool(enabled)
        self.store.set_master_enabled(bool(enabled))
        self._mark_dirty()

    def _mark_dirty(self) -> None:
        """Persist overrides to the store and schedule a background save."""
        self.store.set_overrides(self.overrides)
        if self._save_pending:
            return
        self._save_pending = True

        async def _save() -> None:
            try:
                await self.store.async_save()
            finally:
                self._save_pending = False

        self.hass.async_create_task(_save())

    # ---------------------------------------------------------------- inputs
    def _current_outdoor_solar(self, cfg: dict) -> tuple[float, float]:
        weather = self._global(CONF_WEATHER_ENTITY)
        t_out = 10.0
        sol = 0.0
        wstate = self.hass.states.get(weather) if weather else None
        if wstate is not None:
            try:
                t_out = float(wstate.attributes.get("temperature", t_out))
            except (TypeError, ValueError):
                pass
            sol = solar_proxy(
                wstate.attributes.get("cloud_coverage"),
                wstate.attributes.get("uv_index"),
            )
        outdoor_sensor = cfg.get(CONF_OUTDOOR_SENSOR) or self._global(
            CONF_OUTDOOR_SENSOR
        )
        if outdoor_sensor:
            ostate = self.hass.states.get(outdoor_sensor)
            if ostate is not None:
                try:
                    t_out = float(ostate.state)
                except (TypeError, ValueError):
                    pass
        irr_sensor = cfg.get(CONF_IRRADIANCE_SENSOR)
        if irr_sensor:
            istate = self.hass.states.get(irr_sensor)
            if istate is not None:
                try:
                    sol = max(0.0, min(1.0, float(istate.state) / 1000.0))
                except (TypeError, ValueError):
                    pass
        return t_out, sol

    def _read_optional_temp(self, entity_id: str | None) -> float | None:
        """Read a plausible temperature from an optional sensor, else None."""
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None:
            return None
        try:
            value = float(state.state)
        except (TypeError, ValueError):
            return None
        return value if -50.0 < value < 60.0 else None

    @property
    def active_mode(self) -> str:
        return self.mode_override or self._global(CONF_MODE, DEFAULT_MODE)

    def _weights(self) -> tuple[float, float]:
        mode = self.active_mode
        w_comfort, w_energy = MODE_WEIGHTS.get(mode, MODE_WEIGHTS[DEFAULT_MODE])
        if not self._global(CONF_PRICE_OPTIMIZE, False):
            w_energy = min(w_energy, 0.05)
        return w_comfort, w_energy

    # ----------------------------------------------------------------- cycle
    async def _async_update_data(self) -> dict[str, ZoneResult]:
        self._cycle += 1
        n = self.horizon_steps
        step_min = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)
        weather = self._global(CONF_WEATHER_ENTITY)
        price_entity = self._global(CONF_PRICE_ENTITY)
        w_comfort, w_energy = self._weights()

        t_out_fc, sol_fc = (np.array([]), np.array([]))
        price_fc = np.array([])
        co2_entity = self._global(CONF_CO2_ENTITY)
        co2_enabled = self._global(CONF_CO2_OPTIMIZE, False)
        if weather:
            anchor = self._read_optional_temp(self._global(CONF_OUTDOOR_SENSOR))
            t_out_fc, sol_fc = await async_get_weather_forecast(
                self.hass, weather, n, step_min, anchor_temp=anchor
            )
        price_fc = await async_get_price_forecast(
            self.hass, price_entity, n, step_min
        )
        if co2_entity and co2_enabled:
            co2_fc = await async_get_co2_forecast(self.hass, co2_entity, n)
            price_fc = price_fc * (1.0 + CO2_SCALE * co2_fc / CO2_BASELINE)

        results: dict[str, ZoneResult] = {}
        for zone_id, core in self._zones.items():
            results[zone_id] = await self._update_zone(
                core, t_out_fc, sol_fc, price_fc, w_comfort, w_energy
            )

        if self._cycle % SAVE_EVERY == 0:
            await self._persist()
        return results

    async def _update_zone(
        self,
        core: _ZoneCore,
        t_out_fc: np.ndarray,
        sol_fc: np.ndarray,
        price_fc: np.ndarray,
        w_comfort: float,
        w_energy: float,
    ) -> ZoneResult:
        cfg = core.config
        zone_id = cfg[CONF_ZONE_ID]
        climate_entity = cfg[CONF_CLIMATE_ENTITY]
        name = cfg.get("name", zone_id)
        enabled = bool(self.zone_param(zone_id, CONF_ZONE_ENABLED, True))

        climate_io.read_limits(self.hass, climate_entity, core.runtime)
        indoor = climate_io.read_indoor(
            self.hass, climate_entity, cfg.get(CONF_TEMP_SENSOR)
        )
        # Reject single-sample spikes (e.g. a sensor glitching to 0 C) that would
        # otherwise poison the residual tracker and the learning buffer. The last
        # accepted observation is kept, so the control loop simply coasts one step.
        if (
            indoor is not None
            and core.last_obs is not None
            and abs(indoor - core.last_obs["indoor"]) > MAX_SAMPLE_JUMP
        ):
            _LOGGER.debug(
                "Zone %s: ignoring implausible %.2f C jump (prev %.2f)",
                zone_id,
                indoor - core.last_obs["indoor"],
                core.last_obs["indoor"],
            )
            indoor = None
        current_setpoint = climate_io.read_setpoint(self.hass, climate_entity)
        t_out_now, sol_now = self._current_outdoor_solar(cfg)
        vent_now = self._read_optional_temp(self._global(CONF_VENTILATION_SENSOR))
        now = dt_util.utcnow()

        result = ZoneResult(
            zone_id=zone_id,
            name=name,
            enabled=enabled,
            indoor=indoor,
            current_setpoint=current_setpoint,
        )

        # 1) Disturbance detection from one-step residual.
        in_hold = core.disturbance_until is not None and now < core.disturbance_until
        disturbance = in_hold
        if core.last_obs is not None and indoor is not None:
            prev = core.last_obs
            # Predicted temperature change from the batch model (or default if cold start).
            if core.model is not None:
                predicted_delta = core.model.predict_delta(
                    prev["indoor"], prev["t_out"], prev["sol"], prev["u"],
                    core.tw, prev.get("vent"),
                )
            else:
                predicted_delta = 0.0
            measured_delta = indoor - prev["indoor"]
            residual = measured_delta - predicted_delta
            result.prediction_error = round(residual, 3)

            scale = core.residual_tracker.scale
            drop_threshold = max(
                DISTURBANCE_DROP_MIN, DISTURBANCE_DROP_SIGMA * scale
            )
            if residual < -drop_threshold:
                disturbance = True
                core.disturbance_until = now + DISTURBANCE_HOLD
            elif in_hold and residual > -DISTURBANCE_DROP_MIN:
                disturbance = False
                core.disturbance_until = None

            if not disturbance:
                core.residual_tracker.update(residual)

        result.disturbance = disturbance

        step_min = self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES)

        # ---- Step-spaced buffering for the stable batch fit ------------------
        if indoor is not None and current_setpoint is not None:
            lb = core.last_buffer_obs
            elapsed_ok = (
                lb is not None
                and (now - lb["time"]).total_seconds() >= 0.9 * step_min * 60
            )
            if disturbance:
                core.last_buffer_obs = None
            elif elapsed_ok:
                hour = lb["time"].hour
                core.buffer.append(
                    [
                        lb["indoor"], lb["t_out"], lb["sol"], lb["u"], indoor,
                        hour, lb.get("vent"),
                    ]
                )
                # Online per-hour bias update.
                if core.model is not None:
                    phi_lb = core.model.regressor(
                        lb["indoor"], lb["t_out"], lb["sol"], lb["u"],
                        tw=core.tw, vent=lb.get("vent"),
                    )
                    r = (indoor - lb["indoor"]) - float(phi_lb @ core.model.params)
                    if abs(r) <= OUTLIER_ABS_CAP and 0 <= hour < 24:
                        core.hourly_bias[hour] = (
                            (1.0 - HBIAS_ALPHA) * core.hourly_bias[hour]
                            + HBIAS_ALPHA * r
                        )
                        core.hourly_bias = np.clip(core.hourly_bias, -0.5, 0.5)
                    # Update wall temperature.
                    core.model.tw = core.tw
                    core.model.step(
                        lb["indoor"], lb["t_out"], lb["sol"], lb["u"],
                        hour=hour, vent=lb.get("vent"),
                    )
                    core.tw = core.model.tw
                core.last_buffer_obs = None
            if core.last_buffer_obs is None:
                core.last_buffer_obs = {
                    "indoor": indoor,
                    "t_out": t_out_now,
                    "sol": sol_now,
                    "u": RCModel3R2C.heat_demand(current_setpoint, indoor),
                    "vent": vent_now,
                    "time": now,
                }

        # Cap the rolling buffer.
        max_samples = max(MIN_REFIT_SAMPLES, int(BUFFER_DAYS * 24 * 60 / step_min))
        if len(core.buffer) > max_samples:
            del core.buffer[: len(core.buffer) - max_samples]

        # Periodically re-identify the batch model.
        if (
            self._cycle % self._refit_cycles == 0
            and len(core.buffer) >= MIN_REFIT_SAMPLES
        ):
            first_fit = core.model is None
            core.model = batch_fit_auto(
                core.buffer, step_minutes=step_min,
            )
            if first_fit:
                core.hourly_bias = core.model.hourly_bias.copy()
                core.tw = core.model.tw

        # Record this observation for next cycle.
        if indoor is not None and current_setpoint is not None:
            core.last_obs = {
                "indoor": indoor,
                "t_out": t_out_now,
                "sol": sol_now,
                "u": RCModel3R2C.heat_demand(current_setpoint, indoor),
                "vent": vent_now,
            }

        # Forecast/control from the batch model + online hourly bias.
        if core.model is not None:
            kwargs = dict(hourly_bias=np.clip(core.hourly_bias, -0.5, 0.5))
            kwargs['tw'] = core.tw
            model = replace(core.model, **kwargs)
        else:
            model = RCModel3R2C(
                rmse=None, n_samples=0,
                step_minutes=step_min, model_type="auto",
            )
        result.fit_rmse = model.rmse
        result.k_vent = model.k_vent

        if indoor is None or len(t_out_fc) == 0:
            return result

        comfort_target = float(
            self.zone_param(zone_id, CONF_COMFORT_TARGET, DEFAULT_COMFORT_TARGET)
        )
        comfort_min = float(
            self.zone_param(zone_id, CONF_COMFORT_MIN, DEFAULT_COMFORT_MIN)
        )
        comfort_max = float(
            self.zone_param(zone_id, CONF_COMFORT_MAX, DEFAULT_COMFORT_MAX)
        )

        first_step = now + timedelta(minutes=step_min)
        start_hour = first_step.hour
        vent_fc = (
            None if vent_now is None else np.full(len(t_out_fc), vent_now, dtype=float)
        )

        plan = mpc.solve(
            model=model,
            t0=indoor,
            t_out=t_out_fc,
            sol=sol_fc,
            price=price_fc,
            comfort_target=comfort_target,
            comfort_min=comfort_min,
            comfort_max=comfort_max,
            w_comfort=w_comfort,
            w_energy=w_energy,
            start_hour=start_hour,
            vent=vent_fc,
        )

        free_float = np.asarray(plan.free_float, dtype=float)
        core.coasting = update_coasting(core.coasting, free_float, comfort_max)
        has_authority = not core.coasting

        recommended = recommended_setpoint(
            indoor,
            comfort_min,
            comfort_target,
            comfort_max,
            plan.u0,
            core.coasting,
        )

        if disturbance and core.hold_setpoint is not None:
            recommended = core.hold_setpoint

        result.recommended_setpoint = climate_io.quantise(recommended, core.runtime)
        result.applied_setpoint = current_setpoint
        tolerance = max(
            SETPOINT_READBACK_TOLERANCE,
            core.runtime.effective_step or core.runtime.step or 0.1,
        )
        result.setpoint_in_sync = (
            current_setpoint is not None
            and result.recommended_setpoint is not None
            and abs(current_setpoint - result.recommended_setpoint) <= tolerance
        )
        result.predicted_temperature = (
            float(plan.temperature[0]) if len(plan.temperature) else None
        )
        result.has_authority = has_authority

        step_min = int(self._global(CONF_STEP_MINUTES, DEFAULT_STEP_MINUTES))
        forecast: list[dict] = []
        for k in range(len(plan.temperature)):
            point = {
                "datetime": (now + timedelta(minutes=step_min * (k + 1))).isoformat(),
                "predicted": round(float(plan.temperature[k]), 2),
            }
            if k < len(plan.free_float):
                point["free_float"] = round(float(plan.free_float[k]), 2)
            if k < len(t_out_fc):
                point["outdoor"] = round(float(t_out_fc[k]), 2)
            forecast.append(point)
        result.forecast = forecast
        result.horizon_hours = self._global(CONF_HORIZON_HOURS, DEFAULT_HORIZON_HOURS)
        result.step_minutes = step_min

        baseline_u = max(0.0, comfort_target - indoor)
        result.baseline_heat_demand = round(baseline_u, 2)
        result.planned_heat_demand = round(float(plan.u0), 2)
        result.estimated_savings = round(max(0.0, baseline_u - plan.u0), 2)

        # 2) Guardrails.
        manual = climate_io.detect_manual_override(
            self.hass, climate_entity, core.runtime
        )
        result.manual_override = manual
        if core.runtime.override_until is not None:
            remaining = (core.runtime.override_until - dt_util.now()).total_seconds() / 60.0
            result.override_remaining_min = max(0.0, round(remaining, 1))
        zone_mode = cfg.get(CONF_ZONE_MODE)
        fit_ok = model.rmse is not None and model.rmse <= FIT_RMSE_AUTONOMY_THRESHOLD
        advisory = (
            not enabled
            or zone_mode == ZONE_MODE_ADVISORY
            or manual
            or not fit_ok
            or not self._master_enabled()
        )
        result.advisory = advisory

        if not advisory:
            result.applied = await climate_io.async_write_setpoint(
                self.hass, climate_entity, core.runtime, result.recommended_setpoint
            )
            if not disturbance:
                core.hold_setpoint = result.recommended_setpoint
        return result

    # --------------------------------------------------------------- helpers
    def _master_enabled(self) -> bool:
        return bool(self.hass.data.get(DOMAIN, {}).get("master_enabled", True))

    async def _persist(self) -> None:
        for zone_id, core in self._zones.items():
            if core.model is not None:
                kwargs = dict(hourly_bias=np.clip(core.hourly_bias, -0.5, 0.5))
                kwargs['tw'] = core.tw
                model = replace(core.model, **kwargs)
                self.store.set_model(zone_id, model)
            self.store.set_buffer(zone_id, [list(row) for row in core.buffer])
        await self.store.async_save()

    async def async_train_zone_from_history(self, zone_id: str) -> None:
        return None

    def reset_zone(self, zone_id: str) -> None:
        core = self._zones.get(zone_id)
        if core is not None:
            core.residual_tracker = ResidualTracker(init_scale=0.1)
            core.last_obs = None
            core.last_buffer_obs = None
            core.disturbance_until = None
            core.hold_setpoint = None
            core.model = None
            core.buffer = []
            core.coasting = False
            core.hourly_bias = np.zeros(24)
            core.tw = 0.0
            self.store.clear_zone(zone_id)
