-- Migration: Expenses, Stores, Expense Items, and Budgets
-- Currency: South African Rand (ZAR)

create table if not exists public.stores (
    id uuid primary key default gen_random_uuid(),
    name text not null,
    chain text,
    branch text,
    address text,
    city text,
    latitude double precision,
    longitude double precision,
    created_at timestamptz not null default now()
);

create table if not exists public.expenses (
    id uuid primary key default gen_random_uuid(),
    vendor_name text not null,
    store_id uuid references public.stores(id) on delete set null,
    invoice_number text,
    date date not null default current_date,
    category text not null default 'Groceries',
    subtotal numeric(12,2),
    tax_amount numeric(12,2),
    total_amount numeric(12,2) not null,
    currency text not null default 'ZAR',
    payment_method text default 'Card',
    notes text,
    raw_data jsonb default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists public.expense_items (
    id uuid primary key default gen_random_uuid(),
    expense_id uuid references public.expenses(id) on delete cascade,
    description text not null,
    category text default 'General',
    quantity numeric(10,3) not null default 1.0,
    unit_price numeric(12,2) not null,
    total_price numeric(12,2) not null,
    barcode text,
    created_at timestamptz not null default now()
);

create table if not exists public.budgets (
    id uuid primary key default gen_random_uuid(),
    category text not null unique,
    monthly_limit numeric(12,2) not null,
    currency text not null default 'ZAR',
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- Indexes for performance
create index if not exists idx_expenses_date on public.expenses(date);
create index if not exists idx_expenses_category on public.expenses(category);
create index if not exists idx_expense_items_description on public.expense_items(description);
create index if not exists idx_expense_items_barcode on public.expense_items(barcode);
