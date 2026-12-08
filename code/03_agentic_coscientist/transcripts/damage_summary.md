# Gemma damage summary (development areas, ground-truth labels)

Hurricane Ian caused significant disparate damage across Fort Myers Beach. The hardest-hit areas were Dakota Avenue (destroyed_pct: 41), Sanders Drive (destroyed_pct: 40), and Jefferson Street (destroyed_pct: 38). In contrast, Bayview Boulevard, Palmview Boulevard, and Clearview Boulevard were largely spared, reporting any_damage_pct values of 7, 8, and 8, respectively.

A clear divide exists between the Gulf side and bay side. The Gulf side suffered much higher losses, with a destroyed_pct of 30 and a major_or_destroyed_pct of 44, compared to 6 and 8 on the bay side. Physical factors strongly correlate with this damage; the Gulf side is closer to the coast (median_coast_m: 77) and has a much higher share of buildings in the wave-action flood zone (VE_zone_pct: 81), whereas the bay side has a median_coast_m of 395 and a VE_zone_pct of 9.

Unusual cases highlight the complexity of the event. Buildings destroyed far from the coast, such as on Ibis Street (coast_m: 680), suggest the impact of high winds or inland surge penetration. Conversely, intact buildings very close to the coast, such as on Saint Peters Drive (coast_m: 63), suggest the influence of structural resilience or higher elevation.

One caution is that this table cannot show the specific building materials or construction standards of the structures, which significantly influence survival rates.

---
Number check: 16 numbers quoted; not found in the table: none

Table: out/damage_by_street.csv
