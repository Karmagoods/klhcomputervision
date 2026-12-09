# KLH Business Reality module

This module adds restaurant profiles and methodology-based assessments alongside the existing KLHComputerVision pages. Its data is stored only in data/business_reality.db; it does not use or modify the personal expense database or the computer-vision Supabase tables.

Open the Business Reality page from Streamlit's page navigation. Create a restaurant, then create an assessment. The assessment stores a v1.0 snapshot of all 80 questions, question scores, evidence labels, risks, financial inputs, findings, and 30/60/90-day actions.

Scores are based on scored questions only. Not-evaluated items do not count as failures; not-applicable items are removed from the coverage denominator. Critical risks remain separate from weighted scores. Financial ratios appear only when their required inputs exist. Reports are drafts and must be reviewed before issue.

The first release exports a self-contained printable HTML report. Open it in a browser and use Print to PDF when needed. Assessment text is stored locally; evidence files are not uploaded or attached by this module.
