"""Sensor entities for Predictive Floor Heating."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import CONF_ZONE_ID, DOMAIN
from .coordinator import PredictiveHeatingCoordinator, ZoneResult
from .entity import PredictiveZoneEntity


@dataclass(frozen=True, kw_only=True)
class ZoneSensorDescription(SensorEntityDescription):
    """Describes a per-zone sensor."""

    value_fn: Callable[[ZoneResult], float | None]
    attr_fn: Callable[[ZoneResult], dict] | None = None


SENSORS: tuple[ZoneSensorDescription, ...] = (
    ZoneSensorDescription(
        key="recommended_setpoint",
        translation_key="recommended_setpoint",
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        value_fn=lambda z: z.recommended_setpoint,
        attr_fn=lambda z: {
            "applied_setpoint": z.applied_setpoint,
            "setpoint_in_sync": z.setpoint_in_sync,
            "override_remaining_min": z.override_remaining_min,
        },
    ),
    ZoneSensorDescription(
        key="predicted_temperature",
        translation_key="predicted_temperature",
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        value_fn=lambda z: z.predicted_temperature,
        attr_fn=lambda z: {
            "horizon_hours": z.horizon_hours,
            "step_minutes": z.step_minutes,
            "forecast": z.forecast,
        },
    ),
    ZoneSensorDescription(
        key="estimated_savings",
        translation_key="estimated_savings",
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        value_fn=lambda z: z.estimated_savings,
        attr_fn=lambda z: {
            "baseline_heat_demand": z.baseline_heat_demand,
            "planned_heat_demand": z.planned_heat_demand,
            "note": (
                "max(0, baseline - planned); 0 when the room is at or above "
                "the comfort target"
            ),
        },
    ),
    ZoneSensorDescription(
        key="fit_rmse",
        translation_key="fit_rmse",
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=lambda z: z.fit_rmse,
        attr_fn=lambda z: {"k_vent": z.k_vent},
    ),
    ZoneSensorDescription(
        key="prediction_error",
        translation_key="prediction_error",
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        entity_category=EntityCategory.DIAGNOSTIC,
        value_fn=lambda z: z.prediction_error,
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    coordinator: PredictiveHeatingCoordinator = hass.data[DOMAIN][entry.entry_id][
        "coordinator"
    ]
    entities: list[SensorEntity] = []
    for cfg in {**entry.data, **entry.options}.get("zones", []):
        zone_id = cfg[CONF_ZONE_ID]
        name = cfg.get("name", zone_id)
        for desc in SENSORS:
            entities.append(ZoneSensor(coordinator, zone_id, name, desc))
    async_add_entities(entities)


class ZoneSensor(PredictiveZoneEntity, SensorEntity):
    """A per-zone predictive sensor."""

    entity_description: ZoneSensorDescription

    def __init__(self, coordinator, zone_id, name, description) -> None:
        super().__init__(coordinator, zone_id, name)
        self.entity_description = description
        self._attr_unique_id = f"{coordinator.entry.entry_id}_{zone_id}_{description.key}"

    @property
    def native_value(self) -> float | None:
        zone = self.zone
        if zone is None:
            return None
        return self.entity_description.value_fn(zone)

    @property
    def extra_state_attributes(self) -> dict | None:
        zone = self.zone
        if zone is None or self.entity_description.attr_fn is None:
            return None
        return self.entity_description.attr_fn(zone)
