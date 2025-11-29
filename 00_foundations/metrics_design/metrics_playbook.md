# Metrics Design Playbook

This document outlines how to design metrics for enterprise data science projects.

## Principles

1. **Tie every metric to a decision.**
   If no decision changes when the metric moves, it is a vanity metric.

2. **Separate leading vs lagging metrics.**
   - Leading: operational levers (conversion rate, stock-out rate, click-through rate).
   - Lagging: financial outcomes (revenue, margin, profit).

3. **Define clear metric contracts.**
   - Owner
   - Data source
   - Refresh cadence
   - Calculation logic
   - Known failure modes

4. **Instrument the entire decision loop.**
   Metric design should follow the full loop:
   data → insight → decision → action → outcome → learning.

Use this playbook to document metrics next to your models and pipelines.
