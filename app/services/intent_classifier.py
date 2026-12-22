
from dataclasses import dataclass, field
from typing import List

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


INTENT_CATEGORIES = [
    "ACCOUNT_ACCESS",
    "BILLING_DISPUTE",
    "SYSTEM_OUTAGE",
    "FEATURE_REQUEST",
    "BUG_REPORT",
]

CONFIDENCE_MARGIN = 0.15


@dataclass
class IntentCandidate:
    intent: str
    confidence: float


@dataclass
class TicketIntentResult:
    primary_intent: str
    confidence: float
    secondary_candidates: List[IntentCandidate] = field(
        default_factory=list
    )


# Training examples for enterprise support intent classification.
TRAINING_DATA = [
    # ACCOUNT_ACCESS
    ("I cannot log into my account", "ACCOUNT_ACCESS"),
    ("My password reset link is not working", "ACCOUNT_ACCESS"),
    ("I am locked out after too many login attempts", "ACCOUNT_ACCESS"),
    ("Two factor authentication is failing", "ACCOUNT_ACCESS"),
    ("Please help me recover my account", "ACCOUNT_ACCESS"),
    ("My account credentials are rejected", "ACCOUNT_ACCESS"),
    ("The password recovery email never arrived", "ACCOUNT_ACCESS"),
    ("My account recovery link has expired", "ACCOUNT_ACCESS"),
    ("I am not receiving the login verification email", "ACCOUNT_ACCESS"),
    ("The password reset process is failing", "ACCOUNT_ACCESS"),
    ("I cannot recover access to my user account", "ACCOUNT_ACCESS"),
    ("I forgot my username and cannot sign in", "ACCOUNT_ACCESS"),
    ("My login session keeps expiring", "ACCOUNT_ACCESS"),
    ("I am unable to authenticate into the portal", "ACCOUNT_ACCESS"),

    # BILLING_DISPUTE
    ("I was charged twice for my subscription", "BILLING_DISPUTE"),
    ("My invoice contains an incorrect amount", "BILLING_DISPUTE"),
    ("I want a refund for an unexpected payment", "BILLING_DISPUTE"),
    ("The payment was deducted but the order failed", "BILLING_DISPUTE"),
    ("Why was my credit card charged again", "BILLING_DISPUTE"),
    ("My subscription renewal amount is incorrect", "BILLING_DISPUTE"),
    ("Please refund the incorrect payment on my account", "BILLING_DISPUTE"),
    ("I need a refund for an unauthorized account charge", "BILLING_DISPUTE"),
    ("Please reverse the amount deducted from my account", "BILLING_DISPUTE"),
    ("I was charged incorrectly and want my money back", "BILLING_DISPUTE"),
    ("My account was charged for a service I never purchased", "BILLING_DISPUTE"),
    ("I cancelled my plan but the payment was still taken", "BILLING_DISPUTE"),
    ("There is a duplicate transaction on my credit card", "BILLING_DISPUTE"),
    ("My billing statement shows an unexpected fee", "BILLING_DISPUTE"),

    # SYSTEM_OUTAGE
    ("The application server is completely down", "SYSTEM_OUTAGE"),
    ("Our API is unavailable for all users", "SYSTEM_OUTAGE"),
    ("The production website is not responding", "SYSTEM_OUTAGE"),
    ("We are experiencing a major service disruption", "SYSTEM_OUTAGE"),
    ("Database connectivity is down across the platform", "SYSTEM_OUTAGE"),
    ("The entire system is unavailable", "SYSTEM_OUTAGE"),
    ("All users are experiencing server downtime", "SYSTEM_OUTAGE"),
    ("The production environment is unreachable", "SYSTEM_OUTAGE"),
    ("Our application services are not responding", "SYSTEM_OUTAGE"),
    ("The platform is experiencing a widespread outage", "SYSTEM_OUTAGE"),
    ("The backend infrastructure is unavailable", "SYSTEM_OUTAGE"),
    ("Customers cannot access the website because it is down", "SYSTEM_OUTAGE"),

    # FEATURE_REQUEST
    ("Please add dark mode to the dashboard", "FEATURE_REQUEST"),
    ("I would like an export to Excel feature", "FEATURE_REQUEST"),
    ("Can you introduce role based access controls", "FEATURE_REQUEST"),
    ("We need support for additional languages", "FEATURE_REQUEST"),
    ("Please add custom notification preferences", "FEATURE_REQUEST"),
    ("It would be useful to have a mobile application", "FEATURE_REQUEST"),
    ("Please introduce an advanced search option", "FEATURE_REQUEST"),
    ("We need a feature to schedule automatic reports", "FEATURE_REQUEST"),
    ("Can you add support for multiple user profiles", "FEATURE_REQUEST"),
    ("I would like customizable dashboard widgets", "FEATURE_REQUEST"),
    ("Please provide an option to download reports as PDF", "FEATURE_REQUEST"),
    ("We need integration with third party applications", "FEATURE_REQUEST"),

    # BUG_REPORT
    ("The application crashes when I upload a file", "BUG_REPORT"),
    ("The search button returns incorrect results", "BUG_REPORT"),
    ("I found a calculation error in the report", "BUG_REPORT"),
    ("The dashboard displays duplicate records", "BUG_REPORT"),
    ("The save button does not work on the settings page", "BUG_REPORT"),
    ("The application shows an unexpected error", "BUG_REPORT"),
    ("The page freezes whenever I open the dashboard", "BUG_REPORT"),
    ("The uploaded document displays corrupted data", "BUG_REPORT"),
    ("The notification counter shows the wrong number", "BUG_REPORT"),
    ("The application produces incorrect output", "BUG_REPORT"),
    ("The submit button is broken on the registration page", "BUG_REPORT"),
    ("The report generation feature crashes unexpectedly", "BUG_REPORT"),
]


class IntentClassifier:
    def __init__(self):
        texts, labels = zip(*TRAINING_DATA)

        self.model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ])

        self.model.fit(texts, labels)

    def classify_ticket_intent(
        self,
        text: str,
    ) -> TicketIntentResult:

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Ticket text cannot be empty.")

        probabilities = self.model.predict_proba([text.strip()])[0]
        classes = self.model.classes_

        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )

        primary_intent, primary_confidence = ranked[0]

        secondary_candidates = []

        if len(ranked) > 1:
            second_intent, second_confidence = ranked[1]

            confidence_margin = (
                float(primary_confidence) - float(second_confidence)
            )

            if confidence_margin < CONFIDENCE_MARGIN:
                secondary_candidates.append(
                    IntentCandidate(
                        intent=str(second_intent),
                        confidence=float(second_confidence),
                    )
                )

        return TicketIntentResult(
            primary_intent=str(primary_intent),
            confidence=float(primary_confidence),
            secondary_candidates=secondary_candidates,
        )


# Shared classifier instance
intent_classifier = IntentClassifier()


def classify_ticket_intent(text: str) -> TicketIntentResult:
    """
    Classify a customer support ticket into an enterprise intent.
    """
    return intent_classifier.classify_ticket_intent(text)
