# Synthesis prompts for the demo documents

Both demo document sets are **LLM-synthesized** (the assignment allows this if the
prompts are committed). The prompts below produced the markdown sources in
`demos/sources/`; `scripts/make_demo_docs.py` renders them into the PDFs/CSV the
factory reads. The text was reviewed by hand for internal consistency (supplier
codes in the CSV match the supplier profiles; grades/limits are consistent across
HR documents).

Design intent behind both sets:
- realistic, specific, **testable** facts (numbers, limits, deadlines, steps) so
  generated evals have verifiable key facts;
- facts that only make sense **across two documents** (multi-document cases);
- the briefs deliberately ask for something the documents **cannot** support, to
  exercise the groundability guard (HR: salary bands, payroll dates, medical
  insurance claims; spares: live USD-to-INR exchange rates).

---

## Demo 1 — HR policy documents (3 PDFs)

**System:** You write realistic internal company policy documents. Use numbered
sections with short headings. Every rule must be concrete: numbers, limits,
deadlines, who approves. Do not include salary bands, payroll dates or medical
insurance information anywhere.

**Prompt 1 — leave policy:**
> Write the leave policy (document HR-POL-03, version 4.1, effective 1 April 2026)
> for the shore-based staff of "Meridian Marine Services Pvt. Ltd.", an Indian ship
> management company with offices in Mumbai and Chennai. State that it does not
> apply to seafarers (their leave follows the CBA). Cover: leave year and how to
> apply through the "MeridianOne" HR portal (advance notice for longer annual
> leave), annual leave (entitlement, monthly accrual, pro-rating, probation rule),
> carry forward and encashment, sick leave (medical certificate threshold), casual
> leave (consecutive-day limit), maternity and paternity leave (in line with the
> Maternity Benefit Act, 1961), bereavement leave (define immediate family),
> public holidays and compensatory off (expiry), leave without pay (approvals and
> cap), and a contact e-mail for the HR Helpdesk. About 600–700 words.

**Prompt 2 — travel and expense policy:**
> Write the travel and expense policy (HR-POL-07, version 2.3, effective 1 January
> 2026) for the same company's shore staff. Employee grades are M1–M6. Cover:
> travel approval (extra approval and lead time for international travel; an
> emergency vessel-attendance exception), air and rail class by grade (flight
> duration rule), hotel limits per night by grade and city tier (list the Tier 1
> cities), daily allowance (domestic in INR, international per diem in USD),
> local conveyance rates per km, vessel visits (port pass lead time, mandatory PPE,
> annual PPE reimbursement cap), travel advances (percentage and settlement
> deadline), expense claims (submission deadline, receipt threshold, late-claim
> rule, when reimbursed), and non-reimbursable items. About 500–600 words.

**Prompt 3 — code of conduct and grievance procedure:**
> Write the code of conduct, working hours and grievance procedure (HR-POL-01,
> version 5.0) for the same company. Cover: working hours with a flexible start
> window and core hours, hybrid working (days per week, not during probation),
> dress code (refer to the travel policy for vessel safety clothing), gifts and
> hospitality (value cap in INR, gift register deadline, no cash), annual
> conflict-of-interest declaration, prevention of sexual harassment under the POSH
> Act, 2013 (complaint window, inquiry deadline, Internal Committee e-mail), a
> three-step grievance procedure with response times at each step, a
> whistleblowing hotline that allows anonymous reports, and notice periods by
> grade and probation status. About 450–550 words.

**Regression variant (`docs_v2`)** — produced by deterministic edits in
`scripts/make_demo_docs.py`, not by an LLM: annual leave 24 → 26 days,
carry-forward 10 → 15 days, version 4.1 → 5.0.

---

## Demo 2 — ship-spares procurement documents (CSV + 2 PDFs)

**System:** You write realistic marine technical-procurement data and documents
for a ship management company. Use real equipment makers and models typical of a
bulk carrier / tanker engine room. Prices in USD. Keep codes consistent across
files.

**Prompt 1 — spares catalogue (CSV):**
> Produce a CSV spares catalogue with exactly these columns: part_no, description,
> equipment, maker, unit, unit_price_usd, stock_qty, warehouse, lead_time_days,
> supplier_code, min_order_qty, criticality. 36 rows covering: MAN B&W 6S50MC-C
> main engine, Yanmar 6EY18 auxiliary engine, Alfa Laval MOPX 207 purifier and
> JWP-26 fresh water generator, Sperre HV2/200 air compressor, Aalborg Mission OS
> boiler, Shinko SVS200 ballast pump, generic valves/filters/gaskets, a few
> non-OEM "pattern" deck items, and one Rolls-Royce steering gear kit.
> Warehouses: Singapore, Rotterdam, Mumbai. Supplier codes: SUP-SG01 (Alfa
> Laval/Sperre), SUP-NL02 (MAN and Rolls-Royce steering gear), SUP-IN03 (Shinko,
> generic items, some filters), SUP-DE04 (Yanmar, Aalborg), SUP-CN05 (pattern
> parts only). Criticality A = safety/propulsion critical, B = important,
> C = non-critical; pattern parts must be C. Part numbers follow a maker prefix
> scheme (e.g. MBW-, YAN-, AL-, SPR-, AAL-, SHK-, GEN-, PAT-, STG-).

**Prompt 2 — approved supplier profiles (PDF):**
> Write "Approved Supplier Profiles" (PRC-SUP-02) for the five supplier codes above.
> For each: legal name, location, ports served, OEM authorisations, payment terms,
> quality rating (A preferred / B approved / C restricted), 12-month on-time
> delivery %, and one distinctive operational note (weekly Singapore consolidated
> shipment every Thursday; minimum order value; 24-hour delivery in Mumbai; early
> payment discount; restricted to criticality C items). Add a short section on how
> to report supplier performance issues and when a supplier is downgraded.

**Prompt 3 — spares procurement procedure (PDF):**
> Write the "Spares Procurement Procedure" (PRC-PROC-01, revision 12) for technical
> superintendents and purchasers. Cover: requisitions in the "ShipPlan" system,
> approval limits by total order value in USD including freight (four bands, and a
> no-splitting rule), the competitive-quotation threshold with an OEM sole-source
> exception, freight estimation percentages for air vs sea, urgent orders when a
> vessel risks going off-hire (verbal approval, paperwork deadline), critical spares
> rules (OEM only, supplier rating A or B), delivery via the ship's agent and how
> expected delivery time is computed from the catalogue lead time, "ship spares in
> transit" customs documentation, receipt confirmation and warranty claim window.
