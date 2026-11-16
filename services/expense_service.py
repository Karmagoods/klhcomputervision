import os
import json
import sqlite3
import datetime
from typing import List, Dict, Any, Optional
from services.supabase_client import supabase

# Local fallback SQLite database path
LOCAL_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "expenses.db")
os.makedirs(os.path.dirname(LOCAL_DB_PATH), exist_ok=True)

def _init_local_db():
    """Initializes local SQLite database for offline or zero-configuration persistence."""
    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS expenses (
            id TEXT PRIMARY KEY,
            vendor_name TEXT NOT NULL,
            store_id TEXT,
            invoice_number TEXT,
            date TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'Groceries',
            subtotal REAL,
            tax_amount REAL,
            total_amount REAL NOT NULL,
            currency TEXT NOT NULL DEFAULT 'ZAR',
            payment_method TEXT DEFAULT 'Card',
            notes TEXT,
            raw_data TEXT,
            created_at TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS expense_items (
            id TEXT PRIMARY KEY,
            expense_id TEXT NOT NULL,
            description TEXT NOT NULL,
            category TEXT DEFAULT 'General',
            quantity REAL NOT NULL DEFAULT 1.0,
            unit_price REAL NOT NULL,
            total_price REAL NOT NULL,
            barcode TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (expense_id) REFERENCES expenses (id) ON DELETE CASCADE
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS budgets (
            category TEXT PRIMARY KEY,
            monthly_limit REAL NOT NULL,
            currency TEXT NOT NULL DEFAULT 'ZAR'
        )
    """)
    # Seed default South African common budget categories if empty
    cursor.execute("SELECT COUNT(*) FROM budgets")
    if cursor.fetchone()[0] == 0:
        default_budgets = [
            ("Groceries", 4500.0),
            ("Dining & Takeaway", 1500.0),
            ("Fuel & Transport", 2000.0),
            ("Utilities & Electricity", 2200.0),
            ("Health & Pharmacy", 1000.0),
            ("Entertainment", 1200.0),
            ("Shopping & Retail", 1800.0),
            ("Miscellaneous", 800.0)
        ]
        cursor.executemany("INSERT INTO budgets (category, monthly_limit) VALUES (?, ?)", default_budgets)
    conn.commit()
    conn.close()

_init_local_db()

def is_supabase_ready() -> bool:
    """Checks if Supabase is connected and table 'expenses' is accessible."""
    if not supabase:
        return False
    try:
        supabase.table("expenses").select("id").limit(1).execute()
        return True
    except Exception:
        return False

def save_expense(expense_data: Dict[str, Any], items: List[Dict[str, Any]]) -> str:
    """
    Saves an expense record and its line items to Supabase or local SQLite fallback.
    Returns the expense ID.
    """
    import uuid
    expense_id = str(uuid.uuid4())
    now_iso = datetime.datetime.now().isoformat()
    today_str = expense_data.get("date") or datetime.date.today().isoformat()

    vendor = expense_data.get("vendor_name", "Unknown Store").strip()
    category = expense_data.get("category", "Groceries").strip()
    subtotal = float(expense_data.get("subtotal") or 0.0)
    tax = float(expense_data.get("tax_amount") or 0.0)
    total = float(expense_data.get("total_amount") or (subtotal + tax))
    currency = "ZAR"
    inv_num = expense_data.get("invoice_number", "")
    pay_method = expense_data.get("payment_method", "Card")
    notes = expense_data.get("notes", "")

    # Try Supabase first
    supabase_success = False
    if is_supabase_ready():
        try:
            row = {
                "id": expense_id,
                "vendor_name": vendor,
                "invoice_number": inv_num,
                "date": today_str,
                "category": category,
                "subtotal": subtotal,
                "tax_amount": tax,
                "total_amount": total,
                "currency": currency,
                "payment_method": pay_method,
                "notes": notes,
                "raw_data": expense_data
            }
            supabase.table("expenses").insert(row).execute()

            # Insert line items
            if items:
                db_items = []
                for item in items:
                    db_items.append({
                        "id": str(uuid.uuid4()),
                        "expense_id": expense_id,
                        "description": item.get("description", "Item"),
                        "category": item.get("category", category),
                        "quantity": float(item.get("quantity") or 1.0),
                        "unit_price": float(item.get("unit_price") or 0.0),
                        "total_price": float(item.get("total_price") or 0.0),
                        "barcode": item.get("barcode")
                    })
                supabase.table("expense_items").insert(db_items).execute()
            supabase_success = True
        except Exception as e:
            print(f"Supabase insert failed, falling back to local DB: {e}")
            supabase_success = False

    # Always persist locally as well or as fallback
    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO expenses 
        (id, vendor_name, invoice_number, date, category, subtotal, tax_amount, total_amount, currency, payment_method, notes, raw_data, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        expense_id, vendor, inv_num, today_str, category, subtotal, tax, total,
        currency, pay_method, notes, json.dumps(expense_data), now_iso
    ))

    for item in items:
        item_id = str(uuid.uuid4())
        desc = item.get("description", "Item")
        item_cat = item.get("category", category)
        qty = float(item.get("quantity") or 1.0)
        unit_p = float(item.get("unit_price") or 0.0)
        tot_p = float(item.get("total_price") or (qty * unit_p))
        barcode = item.get("barcode", "")
        cursor.execute("""
            INSERT INTO expense_items
            (id, expense_id, description, category, quantity, unit_price, total_price, barcode, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (item_id, expense_id, desc, item_cat, qty, unit_p, tot_p, barcode, now_iso))

    conn.commit()
    conn.close()

    return expense_id

def get_all_expenses(limit: int = 100) -> List[Dict[str, Any]]:
    """Retrieves list of expenses with item counts and totals."""
    if is_supabase_ready():
        try:
            res = supabase.table("expenses").select("*").order("date", desc=True).limit(limit).execute()
            if res.data:
                return res.data
        except Exception:
            pass

    # Local SQLite
    conn = sqlite3.connect(LOCAL_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM expenses ORDER BY date DESC, created_at DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows

def get_expense_details(expense_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves full expense record with its associated line items."""
    conn = sqlite3.connect(LOCAL_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM expenses WHERE id = ?", (expense_id,))
    exp = cursor.fetchone()
    if not exp:
        conn.close()
        return None
    expense = dict(exp)

    cursor.execute("SELECT * FROM expense_items WHERE expense_id = ?", (expense_id,))
    items = [dict(r) for r in cursor.fetchall()]
    conn.close()
    expense["items"] = items
    return expense

def delete_expense(expense_id: str) -> bool:
    """Deletes an expense and its items."""
    if is_supabase_ready():
        try:
            supabase.table("expenses").delete().eq("id", expense_id).execute()
        except Exception:
            pass
    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM expense_items WHERE expense_id = ?", (expense_id,))
    cursor.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
    conn.commit()
    conn.close()
    return True

def get_monthly_metrics(year: Optional[int] = None, month: Optional[int] = None) -> Dict[str, Any]:
    """Calculates total spend, transaction count, average per transaction for given month."""
    today = datetime.date.today()
    y = year or today.year
    m = month or today.month
    month_prefix = f"{y:04d}-{m:02d}"

    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT COUNT(*), COALESCE(SUM(total_amount), 0), COALESCE(AVG(total_amount), 0)
        FROM expenses
        WHERE strftime('%Y-%m', date) = ?
    """, (month_prefix,))
    count, total, avg = cursor.fetchone()

    # Also compute previous month for comparison
    prev_m = 12 if m == 1 else m - 1
    prev_y = y - 1 if m == 1 else y
    prev_prefix = f"{prev_y:04d}-{prev_m:02d}"
    cursor.execute("""
        SELECT COALESCE(SUM(total_amount), 0)
        FROM expenses
        WHERE strftime('%Y-%m', date) = ?
    """, (prev_prefix,))
    prev_total = cursor.fetchone()[0]

    # Category breakdown for current month
    cursor.execute("""
        SELECT category, SUM(total_amount) as cat_total
        FROM expenses
        WHERE strftime('%Y-%m', date) = ?
        GROUP BY category
        ORDER BY cat_total DESC
    """, (month_prefix,))
    category_totals = {row[0]: row[1] for row in cursor.fetchall()}

    conn.close()

    pct_change = 0.0
    if prev_total > 0:
        pct_change = ((total - prev_total) / prev_total) * 100.0

    return {
        "year": y,
        "month": m,
        "month_str": datetime.date(y, m, 1).strftime("%B %Y"),
        "total_spend": total,
        "tx_count": count,
        "avg_spend": avg,
        "prev_month_total": prev_total,
        "pct_change": pct_change,
        "categories": category_totals
    }

def get_budgets() -> Dict[str, float]:
    """Returns mapping of category -> monthly limit in ZAR."""
    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT category, monthly_limit FROM budgets")
    rows = cursor.fetchall()
    conn.close()
    return {r[0]: float(r[1]) for r in rows}

def set_budget(category: str, limit: float):
    """Sets or updates a monthly budget for a category."""
    conn = sqlite3.connect(LOCAL_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO budgets (category, monthly_limit, currency) VALUES (?, ?, 'ZAR')", (category, limit))
    conn.commit()
    conn.close()

def search_item_price_history(query: str) -> List[Dict[str, Any]]:
    """
    Finds historical logged prices for a product description across past receipts.
    Shows store, date, quantity, unit price in Rands.
    """
    conn = sqlite3.connect(LOCAL_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    like_q = f"%{query.strip()}%"
    cursor.execute("""
        SELECT 
            i.description,
            i.quantity,
            i.unit_price,
            i.total_price,
            e.vendor_name,
            e.date,
            e.id as expense_id
        FROM expense_items i
        JOIN expenses e ON i.expense_id = e.id
        WHERE i.description LIKE ? OR i.barcode = ?
        ORDER BY i.unit_price ASC, e.date DESC
        LIMIT 25
    """, (like_q, query.strip()))
    results = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return results
