---
document_id: MPM-AD
title: Maintenance Policy Manual — Airworthiness Directive Compliance
revision: 3
effective_date: 2026-01-01
issuing_authority: Continuing Airworthiness Management Office
document_family: policy
status: active
synthetic: true
---

# Maintenance Policy Manual — AD Compliance (MPM-AD)

**Revision 3, effective 1 January 2026.** Supersedes Revision 2.

> This document is synthetic. It was written for the ADvisor project to represent an
> internal maintenance policy. It is not the policy of any real organisation.

---

## 1. Purpose and scope

### 1.1
This manual states how the Organisation plans, defers, escalates and records compliance
with Airworthiness Directives (ADs) issued by EASA, and with Service Bulletins (SBs)
referenced by those ADs.

### 1.2
It applies to all aircraft on the Organisation's fleet registry, their installed engines,
propellers and appliances.

### 1.3
This manual is **internal practice**. It never relaxes a regulatory requirement. Where this
manual and an AD differ, the AD prevails and the difference is reported under §6.
Internal rules may be stricter than the AD; they may never be laxer.

---

## 2. Definitions

### 2.1
**Compliance limit** — the point by which an AD requires an action, expressed in flight
hours (FH), flight cycles (FC), calendar time, or a combination with a "whichever occurs
first" condition.

### 2.2
**Planning buffer** — the margin the Organisation applies before the compliance limit so
that work is scheduled, not rushed. See §3.

### 2.3
**Internal due point** — the compliance limit minus the planning buffer. All scheduling
uses the internal due point. The regulatory limit remains the legal deadline.

### 2.4
**Deferral** — a documented decision to perform an AD task later than its internal due
point, but never later than its compliance limit. See §4.

---

## 3. Planning buffer — procedure PRO-AD-010

### 3.1
The standard planning buffer is **10% of the compliance interval**, applied to each limit
of the AD independently (FH, FC and calendar).

### 3.2
The buffer is subject to a floor and a ceiling:

| | Minimum buffer | Maximum buffer |
|---|---|---|
| Flight hours | 25 FH | 200 FH |
| Flight cycles | 25 FC | 200 FC |
| Calendar | 7 days | 30 days |

A computed buffer below the minimum is raised to the minimum; above the maximum it is
reduced to the maximum.

### 3.3
For an **Emergency AD** (EASA reference ending in `-E`) the buffer is **15%** of the
interval, with the same floor and the same ceiling as §3.2.

### 3.4
Where an AD states several limits with a "whichever occurs first" condition, the internal
due point is the earliest of the buffered limits.

### 3.5
**Worked example.** An AD requires an inspection within 600 FH or 12 months, whichever
occurs first, from its effective date. 10% of 600 FH is 60 FH, which lies between the
floor and the ceiling, so the FH buffer is 60 FH. 10% of 12 months is 36.5 days, which
exceeds the 30-day ceiling, so the calendar buffer is 30 days. The internal due point is
therefore 540 FH or 11 months minus 0 days — whichever falls first.

---

## 4. Deferral — procedure PRO-AD-020

### 4.1
An AD task may be deferred past its internal due point only when all of the following
hold:

- a. the compliance limit itself is **not** exceeded, and will not be exceeded by the
  deferral;
- b. the deferral is authorised at the level required by §4.3;
- c. the reason, the new planned date and the remaining margin are recorded in the
  aircraft's compliance record;
- d. the AD does not itself prohibit deferral.

### 4.2
A deferral may never be granted against an Emergency AD (`-E`) or against an AD whose
remaining margin is below **25% of the planning buffer**.

### 4.3
Authority to defer:

| Remaining margin to the compliance limit | Authorised by |
|---|---|
| more than 50% of the interval | Maintenance Planner |
| 20% to 50% of the interval | Continuing Airworthiness Manager |
| less than 20% of the interval | Accountable Manager, with escalation under §5 |

### 4.4
A deferral is granted once. A second deferral of the same AD task on the same aircraft
requires Accountable Manager approval regardless of remaining margin.

---

## 5. Escalation — procedure PRO-AD-030

### 5.1
An AD task is escalated when any of these is true:

- a. the remaining margin falls below **20%** of the compliance interval;
- b. a required part or SB kit is unavailable and the internal due point is within 30 days;
- c. a second deferral is requested (§4.4);
- d. an AD is found to apply to an aircraft that has already passed its compliance limit.

### 5.2
Escalation is raised within **one working day** of the triggering condition, to the
Continuing Airworthiness Manager, who informs the Accountable Manager within **three
working days**.

### 5.3
Case 5.1.d is a compliance breach. The aircraft is withdrawn from service immediately and
the competent authority is notified under procedure PRO-AD-060.

---

## 6. Conflict between this manual and an AD — procedure PRO-AD-040

### 6.1
Where this manual would permit something the AD forbids, the AD prevails without
exception.

### 6.2
The conflict is recorded and reported to the Continuing Airworthiness Manager within five
working days, so this manual can be corrected at its next revision.

---

## 7. Revisions and superseded ADs — procedure PRO-AD-050

### 7.1
Only the **current revision** of an AD is used for planning. A superseded revision is
never cited as the applicable requirement.

### 7.2
When EASA issues a new revision of an AD, compliance is re-assessed against the new
revision within **10 working days** of its effective date. Work already performed under
the previous revision is credited only where the new revision allows it.

### 7.3
Superseded ADs are retained in the records for traceability and may be consulted, but any
reference to one is labelled as superseded.

---

## 8. Determining non-applicability — procedure PRO-AD-070

### 8.1
An AD is recorded as **not applicable** to an aircraft only when the applicability clause
has been read in full and the exclusion is evidenced by one of:

- a. the aircraft model is outside the models listed;
- b. the manufacturer serial number (MSN) is outside the serial numbers or ranges listed;
- c. a modification or Service Bulletin whose embodiment the AD states as an exclusion is
  recorded as embodied on that aircraft;
- d. the affected component part number is not installed.

### 8.2
The evidence under §8.1 is recorded with the determination. A determination of
non-applicability without recorded evidence is not valid.

### 8.3
Where applicability cannot be established from the documents available, the AD is treated
as **applicable** until proven otherwise, and the question is escalated under §5.

---

## 9. Records and evidence — procedure PRO-AD-060

### 9.1
Each AD action is recorded with: AD reference and revision, the action performed, the date,
and the aircraft's flight hours and cycles at the time of the action.

### 9.2
For a repetitive requirement, the recorded action is the reference point from which the
next interval is counted.

### 9.3
Records are retained for the life of the aircraft, and for 24 months after a component is
removed from service.

---

## 10. Roles

| Role | Responsibility under this manual |
|---|---|
| Maintenance Planner | Applies the planning buffer, schedules work, authorises deferrals above 50% margin |
| Continuing Airworthiness Manager | Approves deferrals between 20% and 50%, receives escalations, reviews conflicts |
| Accountable Manager | Approves deferrals below 20% margin and all second deferrals, notified of all escalations |
| Certifying Staff | Performs and certifies the action, records the data required by §9.1 |
