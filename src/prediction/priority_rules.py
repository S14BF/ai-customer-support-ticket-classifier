"""Configurable rule-based priority recommendation system.

IMPORTANT:
The BANKING77 dataset contains 77 customer intent classes and does NOT include
ticket priority labels (High / Medium / Low). Priority is therefore computed
transparently using deterministic domain rules rather than machine learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

PRIORITY_SOURCE_LABEL = "Rule-based priority recommendation (not an ML prediction)"

HIGH_PRIORITY_INTENTS: Set[str] = {
    "compromised_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "card_swallowed",
    "card_payment_not_recognised",
    "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
    "transaction_charged_twice",
    "pin_blocked",
    "terminate_account",
}

MEDIUM_PRIORITY_INTENTS: Set[str] = {
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "cancel_transfer",
    "card_not_working",
    "contactless_not_working",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "extra_charge_on_statement",
    "failed_transfer",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "top_up_failed",
    "top_up_reverted",
    "transfer_not_received_by_recipient",
    "unable_to_verify_identity",
    "verify_source_of_funds",
    "virtual_card_not_working",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
    "card_payment_wrong_exchange_rate",
}

HIGH_URGENCY_KEYWORDS: Set[str] = {
    "stolen",
    "fraud",
    "fraudulent",
    "scam",
    "hacked",
    "unauthorized",
    "unauthorised",
    "compromised",
    "charged twice",
    "double charged",
    "duplicate",
    "urgent",
    "emergency",
    "didn't make this",
    "did not make",
    "not recognise",
    "not recognize",
    "swallowed",
}

MEDIUM_URGENCY_KEYWORDS: Set[str] = {
    "declined",
    "failed",
    "stuck",
    "pending",
    "not working",
    "rejected",
    "error",
    "wrong amount",
    "not received",
    "refund",
    "blocked",
    "missing",
}

NEXT_ACTIONS_BY_INTENT: Dict[str, str] = {
    "compromised_card": "Immediately freeze card, review recent transactions with customer, and initiate fraud replacement.",
    "lost_or_stolen_card": "Freeze card immediately, verify last known transaction, and issue replacement card.",
    "lost_or_stolen_phone": "Suspend mobile wallet tokens (Apple/Google Pay), lock account access, and verify identity.",
    "card_payment_not_recognised": "Verify merchant descriptor, temporarily lock card if unrecognized, and open dispute workflow.",
    "cash_withdrawal_not_recognised": "Lock card immediately, confirm customer location, and escalate to ATM fraud dispute team.",
    "transaction_charged_twice": "Check authorization vs. settled ledger entries; advise pending hold reversal or raise duplicate chargeback.",
    "card_swallowed": "Deactivate swallowed card immediately and order a replacement card.",
    "declined_card_payment": "Check card status, spending limits, 3DS verification logs, and merchant category blocks.",
    "declined_cash_withdrawal": "Verify daily ATM withdrawal limit, PIN status, and international/ATM permissions.",
    "failed_transfer": "Inspect beneficiary IBAN/account details and check compliance/liquidity hold logs.",
    "transfer_not_received_by_recipient": "Provide transfer reference/UTR, confirm settlement window, and initiate trace if overdue.",
    "Refund_not_showing_up": "Verify merchant refund confirmation and check standard 3–5 business day settlement window.",
    "unable_to_verify_identity": "Review KYC document rejection reason and send secure re-verification link.",
}

DEFAULT_ACTION_BY_PRIORITY: Dict[str, str] = {
    "HIGH": "Escalate to priority fraud/security queue and verify customer identity before taking account action.",
    "MEDIUM": "Assign to Tier-1 payment/card support specialist and inspect transaction logs.",
    "LOW": "Send standard policy/help-center guidance and resolve in regular support queue.",
}


@dataclass(frozen=True)
class PriorityDecision:
    priority: str
    priority_source: str
    reasons: List[str]
    recommended_next_action: str


def evaluate_priority(
    predicted_intent: str,
    customer_message: str,
    low_confidence: bool = False,
) -> PriorityDecision:
    """Assign HIGH / MEDIUM / LOW priority using transparent, non-ML rules."""
    normalized_msg = customer_message.lower()
    reasons: List[str] = []

    matched_high_kw = sorted(kw for kw in HIGH_URGENCY_KEYWORDS if kw in normalized_msg)
    matched_med_kw = sorted(kw for kw in MEDIUM_URGENCY_KEYWORDS if kw in normalized_msg)

    if predicted_intent in HIGH_PRIORITY_INTENTS or matched_high_kw:
        priority = "HIGH"
        if predicted_intent in HIGH_PRIORITY_INTENTS:
            reasons.append(f"Intent '{predicted_intent.replace('_', ' ')}' maps to high-risk security/financial rules.")
        if matched_high_kw:
            reasons.append(f"Urgent security/billing signal detected ({', '.join(matched_high_kw[:3])}).")
    elif predicted_intent in MEDIUM_PRIORITY_INTENTS or matched_med_kw:
        priority = "MEDIUM"
        if predicted_intent in MEDIUM_PRIORITY_INTENTS:
            reasons.append(f"Intent '{predicted_intent.replace('_', ' ')}' involves an active card, transfer, or payment issue.")
        if matched_med_kw:
            reasons.append(f"Service disruption keyword detected ({', '.join(matched_med_kw[:3])}).")
    else:
        priority = "LOW"
        reasons.append("Informational or routine account inquiry with no urgent security/payment disruption signals.")

    if low_confidence:
        reasons.append("Model confidence is below review threshold; human triage recommended before automation.")

    next_action = NEXT_ACTIONS_BY_INTENT.get(
        predicted_intent,
        DEFAULT_ACTION_BY_PRIORITY[priority],
    )

    return PriorityDecision(
        priority=priority,
        priority_source=PRIORITY_SOURCE_LABEL,
        reasons=reasons,
        recommended_next_action=next_action,
    )
