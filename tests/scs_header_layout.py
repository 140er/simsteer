"""The plugin's `scsTelemetryMap_t` (PLUGIN_REVID 12) rebuilt as ctypes
structures, so the C++ layout (zones, alignment, padding) is computed rather
than copied.

Each entry below is transcribed from `scs-telemetry-common.hpp`
(scs-telemetry/inc, last upstream commit dated 2023-09-21, PLUGIN_REVID 12,
SHA-256 8e195082bde8876aa5906da8f9bea835bdd7440ee444c308887be52a0f35fbd4),
member for member. `tests/test_scs_fields.py` checks the computed layout
against the zone boundaries printed in that header's comments and against the
offsets the live reader already uses, before trusting it for new fields.
"""

from __future__ import annotations

import ctypes as C

_B, _U, _I, _F, _D = C.c_bool, C.c_uint, C.c_int, C.c_float, C.c_double
_ULL, _LL, _CH = C.c_ulonglong, C.c_longlong, C.c_char
_STR = 64  # `stringsize`


def _struct(name: str, members: list[tuple]) -> type[C.Structure]:
    """(member, type) or (member, type, count) -> a C struct."""
    fields = [(m[0], m[1] * m[2] if len(m) > 2 else m[1]) for m in members]
    return type(name, (C.Structure,), {"_fields_": fields})


def _floats(*names: str) -> list[tuple]:
    return [(n, _F) for n in names]


def _strings(*names: str) -> list[tuple]:
    return [(n, _CH, _STR) for n in names]


def _xyz(prefix: str) -> list[tuple]:
    return _floats(*(prefix + axis for axis in "XYZ"))


_TRAILER_WHEEL_ARRAYS = ("wheelSuspDeflection", "wheelVelocity", "wheelSteering",
                         "wheelRotation", "wheelLift", "wheelLiftOffset")

ScsTrailer = _struct("scsTrailer_t", [
    ("con_b", _struct("trailer_con_b", [
        ("wheelSteerable", _B, 16), ("wheelSimulated", _B, 16),
        ("wheelPowered", _B, 16), ("wheelLiftable", _B, 16)])),
    ("com_b", _struct("trailer_com_b", [("wheelOnGround", _B, 16), ("attached", _B)])),
    ("buffer_b", _CH, 3),
    ("com_ui", _struct("trailer_com_ui", [("wheelSubstance", _U, 16)])),
    ("con_ui", _struct("trailer_con_ui", [("wheelCount", _U)])),
    ("com_f", _struct("trailer_com_f", _floats(
        "cargoDamage", "wearChassis", "wearWheels", "wearBody")
        + [(n, _F, 16) for n in _TRAILER_WHEEL_ARRAYS])),
    ("con_f", _struct("trailer_con_f", [("wheelRadius", _F, 16)])),
    ("com_fv", _struct("trailer_com_fv", _xyz("linearVelocity") + _xyz("angularVelocity")
                       + _xyz("linearAcceleration") + _xyz("angularAcceleration"))),
    ("con_fv", _struct("trailer_con_fv", _xyz("hookPosition") + [
        ("wheelPositionX", _F, 16), ("wheelPositionY", _F, 16),
        ("wheelPositionZ", _F, 16)])),
    ("buffer_fv", _CH, 4),
    ("com_dp", _struct("trailer_com_dp", [
        (n, _D) for n in ("worldX", "worldY", "worldZ",
                          "rotationX", "rotationY", "rotationZ")])),
    ("con_s", _struct("trailer_con_s", _strings(
        "id", "cargoAcessoryId", "bodyType", "brandId", "brand", "name",
        "chainType", "licensePlate", "licensePlateCountry",
        "licensePlateCountryId"))),
])

_TRUCK_F = _floats(
    "speed", "engineRpm", "userSteer", "userThrottle", "userBrake", "userClutch",
    "gameSteer", "gameThrottle", "gameBrake", "gameClutch", "cruiseControlSpeed",
    "airPressure", "brakeTemperature", "fuel", "fuelAvgConsumption", "fuelRange",
    "adblue", "oilPressure", "oilTemperature", "waterTemperature", "batteryVoltage",
    "lightsDashboard", "wearEngine", "wearTransmission", "wearCabin", "wearChassis",
    "wearWheels", "truckOdometer", "routeDistance", "routeTime", "speedLimit",
) + [("truck_" + n, _F, 16) for n in _TRAILER_WHEEL_ARRAYS]

_TRUCK_B = [(n, _B) for n in (
    "parkBrake", "motorBrake", "airPressureWarning", "airPressureEmergency",
    "fuelWarning", "adblueWarning", "oilPressureWarning", "waterTemperatureWarning",
    "batteryVoltageWarning", "electricEnabled", "engineEnabled", "wipers",
    "blinkerLeftActive", "blinkerRightActive", "blinkerLeftOn", "blinkerRightOn",
    "lightsParking", "lightsBeamLow", "lightsBeamHigh", "lightsBeacon",
    "lightsBrake", "lightsReverse", "lightsHazard", "cruiseControl")] + [
    ("truck_wheelOnGround", _B, 16), ("shifterToggle", _B, 2)] + [(n, _B) for n in (
    "differentialLock", "liftAxle", "liftAxleIndicator", "trailerLiftAxle",
    "trailerLiftAxleIndicator")]

ScsTelemetryMap = _struct("scsTelemetryMap_t", [
    # zone 1: handling values (offset 0)
    ("sdkActive", _B), ("placeHolder", _CH, 3), ("paused", _B), ("placeHolder2", _CH, 3),
    ("time", _ULL), ("simulatedTime", _ULL), ("renderTime", _ULL),
    ("multiplayerTimeOffset", _LL),
    # zone 2: unsigned ints (40)
    ("scs_values", _struct("scs_values", [
        (n, _U) for n in ("telemetry_plugin_revision", "version_major", "version_minor",
                          "game", "telemetry_version_game_major",
                          "telemetry_version_game_minor")])),
    ("common_ui", _struct("common_ui", [("time_abs", _U)])),
    ("config_ui", _struct("config_ui", [
        (n, _U) for n in ("gears", "gears_reverse", "retarderStepCount",
                          "truckWheelCount", "selectorCount", "time_abs_delivery",
                          "maxTrailerCount", "unitCount", "plannedDistanceKm")])),
    ("truck_ui", _struct("truck_ui", [
        ("shifterSlot", _U), ("retarderBrake", _U), ("lightsAuxFront", _U),
        ("lightsAuxRoof", _U), ("truck_wheelSubstance", _U, 16),
        ("hshifterPosition", _U, 32), ("hshifterBitmask", _U, 32)])),
    ("gameplay_ui", _struct("gameplay_ui", [
        (n, _U) for n in ("jobDeliveredDeliveryTime", "jobStartingTime",
                          "jobFinishedTime")])),
    ("buffer_ui", _CH, 48),
    # zone 3: ints (500)
    ("common_i", _struct("common_i", [("restStop", _I)])),
    ("truck_i", _struct("truck_i", [("gear", _I), ("gearDashboard", _I),
                                    ("hshifterResulting", _I, 32)])),
    ("gameplay_i", _struct("gameplay_i", [("jobDeliveredEarnedXp", _I)])),
    ("buffer_i", _CH, 56),
    # zone 4: floats (700)
    ("common_f", _struct("common_f", [("scale", _F)])),
    ("config_f", _struct("config_f", _floats(
        "fuelCapacity", "fuelWarningFactor", "adblueCapacity", "adblueWarningFactor",
        "airPressureWarning", "airPressurEmergency", "oilPressureWarning",
        "waterTemperatureWarning", "batteryVoltageWarning", "engineRpmMax",
        "gearDifferential", "cargoMass") + [
        ("truckWheelRadius", _F, 16), ("gearRatiosForward", _F, 24),
        ("gearRatiosReverse", _F, 8), ("unitMass", _F)])),
    ("truck_f", _struct("truck_f", _TRUCK_F)),
    ("gameplay_f", _struct("gameplay_f", _floats(
        "jobDeliveredCargoDamage", "jobDeliveredDistanceKm", "refuelAmount"))),
    ("job_f", _struct("job_f", [("cargoDamage", _F)])),
    ("buffer_f", _CH, 28),
    # zone 5: bools (1500)
    ("config_b", _struct("config_b", [
        ("truckWheelSteerable", _B, 16), ("truckWheelSimulated", _B, 16),
        ("truckWheelPowered", _B, 16), ("truckWheelLiftable", _B, 16),
        ("isCargoLoaded", _B), ("specialJob", _B)])),
    ("truck_b", _struct("truck_b", _TRUCK_B)),
    ("gameplay_b", _struct("gameplay_b", [("jobDeliveredAutoparkUsed", _B),
                                          ("jobDeliveredAutoloadUsed", _B)])),
    ("buffer_b", _CH, 25),
    # zone 6: float vectors (1640)
    ("config_fv", _struct("config_fv", _xyz("cabinPosition") + _xyz("headPosition")
                          + _xyz("truckHookPosition") + [
        ("truckWheelPositionX", _F, 16), ("truckWheelPositionY", _F, 16),
        ("truckWheelPositionZ", _F, 16)])),
    ("truck_fv", _struct("truck_fv", _xyz("lv_acceleration") + _xyz("av_acceleration")
                         + _xyz("acceleration") + _xyz("aa_acceleration")
                         + _xyz("cabinAV") + _xyz("cabinAA"))),
    ("buffer_fv", _CH, 60),
    # zone 7: float placements (2000)
    ("truck_fp", _struct("truck_fp", _xyz("cabinOffset") + _xyz("cabinOffsetrotation")
                         + _xyz("headOffset") + _xyz("headOffsetrotation"))),
    ("buffer_fp", _CH, 152),
    # zone 8: double placements (2200)
    ("truck_dp", _struct("truck_dp", [
        (n, _D) for n in ("coordinateX", "coordinateY", "coordinateZ",
                          "rotationX", "rotationY", "rotationZ")])),
    ("buffer_dp", _CH, 52),
    # zone 9: strings (2300)
    ("config_s", _struct("config_s", _strings(
        "truckBrandId", "truckBrand", "truckId", "truckName", "cargoId", "cargo",
        "cityDstId", "cityDst", "compDstId", "compDst", "citySrcId", "citySrc",
        "compSrcId", "compSrc") + [("shifterType", _CH, 16)] + _strings(
        "truckLicensePlate", "truckLicensePlateCountryId",
        "truckLicensePlateCountry") + [("jobMarket", _CH, 32)])),
    ("gameplay_s", _struct("gameplay_s", [("fineOffence", _CH, 32)] + _strings(
        "ferrySourceName", "ferryTargetName", "ferrySourceId", "ferryTargetId",
        "trainSourceName", "trainTargetName", "trainSourceId", "trainTargetId"))),
    ("buffer_s", _CH, 20),
    # zone 10: unsigned long long (4000)
    ("config_ull", _struct("config_ull", [("jobIncome", _ULL)])),
    ("buffer_ull", _CH, 192),
    # zone 11: long long (4200)
    ("gameplay_ll", _struct("gameplay_ll", [
        (n, _LL) for n in ("jobCancelledPenalty", "jobDeliveredRevenue", "fineAmount",
                           "tollgatePayAmount", "ferryPayAmount", "trainPayAmount")])),
    ("buffer_ll", _CH, 52),
    # zone 12: special events (4300)
    ("special_b", _struct("special_b", [(n, _B) for n in (
        "onJob", "jobFinished", "jobCancelled", "jobDelivered", "fined", "tollgate",
        "ferry", "train", "refuel", "refuelPayed")])),
    ("buffer_special", _CH, 90),
    # zone 13: substances (4400)
    ("substances", _struct("substances", [("substance", _CH * _STR, 25)])),
    # zone 14: trailers (6000)
    ("trailer", _struct("trailer_block", [("trailer", ScsTrailer, 10)])),
])

# Zone start offsets printed in the header's "START OF ... ZONE AT OFFSET"
# comments (first member of each zone).
ZONE_FIRST_MEMBER = {
    0: "sdkActive", 40: "scs_values", 500: "common_i", 700: "common_f",
    1500: "config_b", 1640: "config_fv", 2000: "truck_fp", 2200: "truck_dp",
    2300: "config_s", 4000: "config_ull", 4200: "gameplay_ll",
    4300: "special_b", 4400: "substances", 6000: "trailer",
}
HEADER_TRAILER_SIZE = 1560       # "scsTrailer_t // Size: 1560"


def offset(*path: str | int) -> int:
    """Byte offset of a member, e.g. offset("truck_f", "speedLimit").

    An int path element indexes an array: offset("trailer", "trailer", 0, "com_b").
    """
    cls, total = ScsTelemetryMap, 0
    for step in path:
        if isinstance(step, int):
            cls = cls._type_
            total += step * C.sizeof(cls)
        else:
            total += getattr(cls, step).offset
            cls = dict(cls._fields_)[step]
    return total
