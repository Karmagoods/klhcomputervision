import requests
from typing import Dict, Any, List, Optional
from services.expense_service import search_item_price_history

# Common South African supermarket benchmarks (in ZAR)
# Serves as reference/baseline comparison before users build their full receipt history
SA_GROCERY_BENCHMARKS = {
    "fresh milk 2l": {
        "Checkers": 35.99,
        "Pick n Pay": 36.99,
        "Woolworths": 39.99,
        "Spar": 37.50,
        "Shoprite": 33.99
    },
    "white bread 700g": {
        "Checkers": 18.99,
        "Pick n Pay": 19.49,
        "Woolworths": 21.99,
        "Spar": 19.99,
        "Shoprite": 17.99
    },
    "eggs large 18pk": {
        "Checkers": 64.99,
        "Pick n Pay": 66.99,
        "Woolworths": 74.99,
        "Spar": 67.99,
        "Shoprite": 62.99
    },
    "sunflower oil 2l": {
        "Checkers": 69.99,
        "Pick n Pay": 72.99,
        "Woolworths": 79.99,
        "Spar": 74.99,
        "Shoprite": 67.99
    },
    "sugar white 2.5kg": {
        "Checkers": 59.99,
        "Pick n Pay": 61.99,
        "Woolworths": 64.99,
        "Spar": 62.50,
        "Shoprite": 58.99
    },
    "instant coffee 200g": {
        "Checkers": 129.99,
        "Pick n Pay": 134.99,
        "Woolworths": 149.99,
        "Spar": 139.99,
        "Shoprite": 124.99
    },
    "chicken breasts 1kg": {
        "Checkers": 89.99,
        "Pick n Pay": 92.99,
        "Woolworths": 109.99,
        "Spar": 94.99,
        "Shoprite": 84.99
    }
}

def lookup_open_food_facts_barcode(barcode: str) -> Optional[Dict[str, Any]]:
    """
    Looks up a product by barcode in Open Food Facts (Free, open database).
    Returns product name, brand, categories, image URL.
    """
    cleaned_barcode = "".join(filter(str.isdigit, str(barcode).strip()))
    if not cleaned_barcode:
        return None

    url = f"https://world.openfoodfacts.org/api/v2/product/{cleaned_barcode}.json"
    headers = {"User-Agent": "KLHPriceTracker/1.0 (admin@klh.local)"}

    try:
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("status") == 1 and "product" in data:
                p = data["product"]
                return {
                    "source": "Open Food Facts",
                    "barcode": cleaned_barcode,
                    "product_name": p.get("product_name") or p.get("product_name_en") or "Unknown Product",
                    "brand": p.get("brands") or "Generic",
                    "quantity": p.get("quantity", ""),
                    "image_url": p.get("image_front_url") or p.get("image_url"),
                    "categories": p.get("categories", ""),
                    "nutriscore": p.get("nutriscore_grade", "").upper()
                }
    except Exception as e:
        print(f"Open Food Facts lookup error: {e}")
    return None

def search_open_food_facts_text(query: str, page_size: int = 5) -> List[Dict[str, Any]]:
    """Searches Open Food Facts by keyword."""
    if not query.strip():
        return []
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {
        "search_terms": query.strip(),
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": page_size
    }
    headers = {"User-Agent": "KLHPriceTracker/1.0 (admin@klh.local)"}
    results = []
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            for p in data.get("products", []):
                name = p.get("product_name") or p.get("product_name_en")
                if name:
                    results.append({
                        "barcode": p.get("code", ""),
                        "product_name": name,
                        "brand": p.get("brands", "Generic"),
                        "quantity": p.get("quantity", ""),
                        "image_url": p.get("image_front_small_url") or p.get("image_url")
                    })
    except Exception as e:
        print(f"Open Food Facts text search error: {e}")
    return results

def get_complete_product_price_intelligence(query: str, barcode: Optional[str] = None) -> Dict[str, Any]:
    """
    Gathers:
    1. Recorded user purchases for this product from your own receipts.
    2. Open Food Facts product details (if barcode or match found).
    3. Benchmark retail prices (if matching common goods).
    4. Best store recommendation.
    """
    user_history = search_item_price_history(barcode if barcode else query)

    off_details = None
    if barcode:
        off_details = lookup_open_food_facts_barcode(barcode)

    # Check benchmark matches
    q_lower = query.lower().strip()
    matched_benchmark = None
    for k, v in SA_GROCERY_BENCHMARKS.items():
        if k in q_lower or any(word in q_lower for word in k.split() if len(word) > 3):
            matched_benchmark = {"item": k, "prices": v}
            break

    # Calculate statistics from user history
    stats = {
        "history_count": len(user_history),
        "min_price": None,
        "min_store": None,
        "max_price": None,
        "max_store": None,
        "avg_price": None,
        "price_history": user_history,
        "off_details": off_details,
        "benchmark": matched_benchmark
    }

    if user_history:
        prices = [h["unit_price"] for h in user_history if h.get("unit_price") and h["unit_price"] > 0]
        if prices:
            stats["min_price"] = min(prices)
            stats["max_price"] = max(prices)
            stats["avg_price"] = sum(prices) / len(prices)

            # Identify stores
            for h in user_history:
                if h["unit_price"] == stats["min_price"]:
                    stats["min_store"] = h["vendor_name"]
                if h["unit_price"] == stats["max_price"]:
                    stats["max_store"] = h["vendor_name"]

    return stats
