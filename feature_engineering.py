import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder


MONTH_MAP = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

class BankFeatureEngineer(BaseEstimator, TransformerMixin):

    EDU_MAP = {
        "illiterate": 0,
        "basic.4y": 1,
        "basic.6y": 2,
        "basic.9y": 3,
        "high.school": 4,
        "professional.course": 5,
        "university.degree": 6,
    }

    DOW_MAP = {
        "mon": 0, "tue": 1, "wed": 2,
        "thu": 3, "fri": 4,
    }

    def __init__(
        self,
        add_contact_history=False,
        add_macro_interactions=False,
        add_month_freq=False,
        use_cyclic_time=False,
        use_ordinal_education=False,
        drop_raw_pdays=False,
        drop_features=None,
        add_age_squared=False,
    ):
        self.add_contact_history = add_contact_history
        self.add_macro_interactions = add_macro_interactions
        self.add_month_freq = add_month_freq
        self.use_cyclic_time = use_cyclic_time
        self.use_ordinal_education = use_ordinal_education
        self.drop_raw_pdays = drop_raw_pdays
        self.drop_features = drop_features
        self.add_age_squared = add_age_squared

    def fit(self, X, y=None):

        if self.add_month_freq:
            self.month_freq_ = (
                X["month"]
                .value_counts(normalize=True)
                .to_dict()
            )

        if self.use_ordinal_education:
            self.edu_encoder_ = OrdinalEncoder(
                categories=[list(self.EDU_MAP.keys())],
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
            )

            encoded_education = self.edu_encoder_.fit_transform(
                X[["education"]].astype(object)
            ).ravel()

            self.edu_median_ = np.nanmedian(encoded_education)
        return self

    def transform(self, X):
        df = X.copy()

        for col in df.select_dtypes(
            include=["category", "string"]
        ).columns:
            df[col] = df[col].astype(object)

        df = df.drop(
            columns=["duration", "campaign", "year", "year_month"],
            errors="ignore",
        )

        if self.add_contact_history:
            df["was_contacted"] = (df["pdays"] != 999).astype(int)

            df["pdays_clean"] = df["pdays"].replace(999, -1)

            df["has_previous_contacts"] = (
                df["previous"] > 0
            ).astype(int)

        if self.add_macro_interactions:
            df["age_euribor_interaction"] = (
                df["age"] * df["euribor3m"]
            )

            df["euribor_to_employed"] = (
                df["euribor3m"] / (df["nr.employed"] / 1000)
            )

        if self.add_month_freq:
            df["month_freq"] = (
                df["month"].map(self.month_freq_).fillna(0)
            )

        if self.use_cyclic_time:
            m = df["month"].map(MONTH_MAP)
            d = df["day_of_week"].map(self.DOW_MAP)

            df["month_sin"] = np.sin(2 * np.pi * m / 12)
            df["month_cos"] = np.cos(2 * np.pi * m / 12)

            df["dow_sin"] = np.sin(2 * np.pi * d / 7)
            df["dow_cos"] = np.cos(2 * np.pi * d / 7)

            df = df.drop(columns=["month", "day_of_week"])

        if self.use_ordinal_education:
            df["education_is_unknown"] = (
                df["education"] == "unknown"
            ).astype(int)
            
            encoded_education = self.edu_encoder_.transform(
                df[["education"]].astype(object)
            ).ravel()

            df["education_ord"] = np.where(
                np.isnan(encoded_education),
                self.edu_median_,
                encoded_education,
            )

            df = df.drop(columns="education")

        if self.drop_raw_pdays:
            df = df.drop(columns="pdays", errors="ignore")

        if self.add_age_squared:
            df["age_squared"] = df["age"] ** 2

        if self.drop_features:
            df = df.drop(
                columns=list(self.drop_features),
                errors="ignore",
            )

        return df