"""KLH Business Reality v1.0 assessment method and calculations."""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class Dimension:
    key: str
    name: str
    weight: float

@dataclass(frozen=True)
class Question:
    id: str
    dimension: str
    text: str

DIMENSIONS = (
    Dimension("financial_health", "Financial health", 20),
    Dimension("cost_of_sales", "Cost of sales", 20),
    Dimension("stock_purchasing", "Stock and purchasing", 15),
    Dimension("kitchen_operations", "Kitchen operations", 15),
    Dimension("people_productivity", "People and productivity", 10),
    Dimension("customer_experience", "Customer experience", 10),
    Dimension("management_systems", "Management and systems", 5),
    Dimension("business_growth", "Business growth", 5),
)

_QUESTION_TEXT = {
    "financial_health": [
        "Are sales recorded daily and reported by trading day, channel and major category where useful?",
        "Can management reconcile POS sales, payment methods, refunds, discounts and cash takings?",
        "Are sales figures reported net of VAT where applicable and consistently across periods?",
        "Are monthly management accounts or a usable income-and-expense summary prepared?",
        "Are major operating expenses identified, reviewed and compared over time?",
        "Can management explain the difference between gross profit, operating profit and cash in the bank?",
        "Are supplier balances, customer debts (if any), tax obligations and other short-term commitments monitored?",
        "Is cash flow forecast or reviewed sufficiently to anticipate pressure points?",
        "Are unusual variances investigated and documented?",
        "Are financial decisions based on current, sufficiently reliable information?",
    ],
    "cost_of_sales": [
        "Is actual cost of sales calculated using opening stock + purchases - closing stock, adjusted consistently for transfers and other relevant movements?",
        "Are opening and closing stock values taken at consistent dates and valuation methods?",
        "Are food, beverage and other cost categories separated where useful and possible?",
        "Are sales and cost figures aligned to the same period and accounting basis?",
        "Are core recipes documented with ingredient quantities and current unit costs?",
        "Are portion sizes defined and checked in practice?",
        "Are supplier price changes reflected in recipe costs?",
        "Are menu selling prices reviewed against costs, demand, competition and customer value?",
        "Is theoretical recipe cost compared with actual cost where reliable data exists?",
        "Are unexplained variances investigated rather than accepted as normal?",
        "Are discounts, staff meals, complimentary items, spoilage and transfers recorded consistently?",
    ],
    "stock_purchasing": [
        "Is there a current approved supplier list and clear ordering responsibility?",
        "Are orders based on sales patterns, par levels, lead times and available stock?",
        "Are deliveries checked against order, quantity, quality and invoice?",
        "Are price or quantity discrepancies recorded and resolved?",
        "Are stock items described and units of measure consistent?",
        "Are stock counts conducted at a defined frequency by suitably briefed staff?",
        "Are high-value or high-risk items counted more frequently where justified?",
        "Are stock adjustments, transfers, breakages and wastage recorded with reasons?",
        "Is stock stored, labelled and rotated appropriately?",
        "Are slow-moving, expired, damaged or excess items identified?",
        "Are supplier prices and performance reviewed periodically?",
    ],
    "kitchen_operations": [
        "Are opening, preparation, service and closing routines defined?",
        "Are prep quantities based on expected demand and recent sales?",
        "Are batch sizes and replenishment decisions controlled?",
        "Are recipe methods, yields and finished portions consistent?",
        "Are handovers between preparation and service clear?",
        "Are ticket times, bottlenecks, re-fires and order errors monitored where practical?",
        "Is waste recorded by item, quantity, reason and, where possible, cost?",
        "Are holding, cooling, reheating and temperature controls managed in accordance with applicable requirements?",
        "Are cleaning and equipment care routines assigned and checked?",
        "Are equipment faults and maintenance issues logged and prioritised?",
        "Can the kitchen deliver the menu during peak periods without avoidable quality or safety compromise?",
    ],
    "people_productivity": [
        "Are roles, responsibilities and reporting lines clear on each shift?",
        "Are rosters built around expected demand and trading hours?",
        "Are actual hours, overtime and absence monitored?",
        "Are labour costs understood using a consistent definition?",
        "Are staff trained for the tasks they perform?",
        "Are new employees inducted and supervised?",
        "Are shift handovers and daily briefings effective?",
        "Are performance expectations and service standards clear?",
        "Are workload pressure points or idle periods identified?",
        "Are staffing and employment practices reviewed with appropriate professional advice where needed?",
    ],
    "customer_experience": [
        "Are service expectations defined for greeting, ordering, delivery and complaint handling?",
        "Are orders checked for accuracy before handover?",
        "Are waiting times understood during busy and quiet periods?",
        "Are customer complaints and recurring issues recorded?",
        "Are refunds, remakes and service recovery reviewed for patterns?",
        "Is food presentation and product consistency checked?",
        "Are online reviews and customer feedback monitored and responded to appropriately?",
        "Are menus, prices and product descriptions clear and current?",
        "Are accessibility, cleanliness and customer-facing facilities considered?",
        "Does management use customer feedback to make practical improvements?",
    ],
    "management_systems": [
        "Is there a daily or weekly management review routine?",
        "Are opening, closing and cash-up responsibilities assigned?",
        "Are cash, refunds, voids, discounts and complimentary items controlled?",
        "Are POS permissions and user access appropriate?",
        "Are key operating procedures current and used?",
        "Are maintenance, incidents and corrective actions logged?",
        "Are managers assigned measurable responsibilities?",
        "Are key figures reviewed and acted upon at an agreed frequency?",
        "Are business records stored securely with appropriate access?",
    ],
    "business_growth": [
        "Is the target customer and value proposition understood?",
        "Does management know which menu items sell most and contribute most?",
        "Are sales trends reviewed by day, daypart and channel where possible?",
        "Are promotions evaluated for contribution rather than revenue alone?",
        "Are customer retention and repeat business considered?",
        "Are delivery, takeaway, catering or other channels assessed for true contribution and operational fit?",
        "Are pricing and menu changes tested thoughtfully?",
        "Does the business have a short, realistic improvement or growth plan?",
    ],
}

QUESTIONS = tuple(
    Question(f"{dimension.key}-{index:02d}", dimension.key, text)
    for dimension in DIMENSIONS
    for index, text in enumerate(_QUESTION_TEXT[dimension.key], start=1)
)
QUESTIONS_BY_DIMENSION = {
    dimension.key: tuple(q for q in QUESTIONS if q.dimension == dimension.key)
    for dimension in DIMENSIONS
}
EVIDENCE_TYPES = ("Verified", "Observed", "Reported", "Estimated", "Not assessed")
CONFIDENCE_LEVELS = ("High", "Medium", "Low", "Insufficient")
RISK_SEVERITIES = ("Critical", "High", "Moderate", "Low")
RISK_CATEGORIES = ("Food safety", "Cash and payment control", "Financial", "People", "Customer", "Operational", "Other")


def calculate_scorecard(responses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Calculate dimension averages, question coverage and weighted score."""
    rows = []
    assessed_weight = 0.0
    weighted_score_sum = 0.0
    weighted_coverage = 0.0
    applicable_weight = 0.0
    for dimension in DIMENSIONS:
        questions = QUESTIONS_BY_DIMENSION[dimension.key]
        scores = []
        not_applicable = 0
        for question in questions:
            response = responses.get(question.id, {})
            state = response.get("evaluation_status", "not_evaluated")
            score = response.get("score")
            if state == "scored" and score is not None:
                scores.append(float(score))
            elif state == "not_applicable":
                not_applicable += 1
        applicable = len(questions) - not_applicable
        coverage = len(scores) / applicable if applicable else None
        average = sum(scores) / len(scores) if scores else None
        if average is not None:
            assessed_weight += dimension.weight
            weighted_score_sum += average * dimension.weight
        if coverage is not None:
            weighted_coverage += dimension.weight * coverage
            applicable_weight += dimension.weight
        rows.append({
            "key": dimension.key, "name": dimension.name, "weight": dimension.weight,
            "average": average, "scored_count": len(scores),
            "not_applicable_count": not_applicable, "applicable_count": applicable,
            "coverage": coverage,
            "weighted_contribution": average * dimension.weight / 100 if average is not None else None,
        })
    overall = weighted_score_sum / assessed_weight if assessed_weight else None
    coverage_percent = weighted_coverage / applicable_weight * 100 if applicable_weight else 0.0
    return {
        "dimensions": rows,
        "overall_score": overall,
        "assessed_weight": assessed_weight,
        "weighted_question_coverage": coverage_percent,
        "is_provisional": bool(assessed_weight and coverage_percent < 100),
    }


def calculate_financial_metrics(inputs: dict[str, Any]) -> dict[str, float | None]:
    """Calculate restaurant metrics only when required inputs are present."""
    net_sales = _positive(inputs.get("net_sales"))
    opening = _number(inputs.get("opening_stock"))
    purchases = _number(inputs.get("purchases"))
    closing = _number(inputs.get("closing_stock"))
    adjustments = _number(inputs.get("cost_adjustments"))
    labour = _number(inputs.get("labour_cost"))
    waste = _number(inputs.get("waste_value"))
    waste_denominator = _positive(inputs.get("waste_denominator"))
    cos = opening + purchases - closing + adjustments if all(v is not None for v in (opening, purchases, closing, adjustments)) else None
    gross_profit = net_sales - cos if net_sales is not None and cos is not None else None
    prime_cost = cos + labour if cos is not None and labour is not None else None
    return {
        "cost_of_sales": cos,
        "cost_of_sales_pct": cos / net_sales * 100 if cos is not None and net_sales is not None else None,
        "gross_profit": gross_profit,
        "labour_pct": labour / net_sales * 100 if labour is not None and net_sales is not None else None,
        "prime_cost": prime_cost,
        "prime_cost_pct": prime_cost / net_sales * 100 if prime_cost is not None and net_sales is not None else None,
        "waste_pct": waste / waste_denominator * 100 if waste is not None and waste_denominator is not None and str(inputs.get("waste_denominator_label", "")).strip() else None,
    }


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _positive(value: Any) -> float | None:
    number = _number(value)
    return number if number is not None and number > 0 else None
