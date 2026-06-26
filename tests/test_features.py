import pandas as pd

from flight_delay_prediction.features import FlightFeatureBuilder, hhmm_to_minutes


def test_hhmm_to_minutes() -> None:
    assert hhmm_to_minutes(1435) == 875
    assert pd.isna(hhmm_to_minutes(2460))


def test_feature_builder_adds_route_and_time_features() -> None:
    frame = pd.DataFrame(
        [
            {
                "month": 1,
                "day_of_month": 1,
                "day_of_week": 6,
                "op_unique_carrier": "DL",
                "origin": "JFK",
                "dest": "LAX",
                "crs_dep_time": 930,
                "crs_arr_time": 1230,
                "crs_elapsed_time": 360,
                "distance": 2475,
            }
        ]
    )

    transformed = FlightFeatureBuilder().transform(frame)

    assert transformed.loc[0, "route"] == "JFK_LAX"
    assert transformed.loc[0, "dep_hour"] == 9
    assert transformed.loc[0, "is_weekend"] == 1

