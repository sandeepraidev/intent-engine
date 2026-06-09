"""Per-intent phrase templates + slot vocabularies for synthetic data generation.

Each template is a Python ``str.format``-style string with named slots. A template
is the unit of *provenance*: the splitter keeps every instance of one template on
the same side of the train/test split so near-duplicates can't leak (see
``opsintent/pipeline/split.py``).

Design goals:
  * Variety of register — alerts, questions, terse pager text, full sentences, imperatives.
  * Slots cover vendors, datasets, batches, stages, times, consumers, severities.
  * Templates carry the *core* intent only; peripheral signals (time/severity) are
    injected by augmentation and must NOT change the label (precedence guarantees this).
"""

from __future__ import annotations

from opsintent.schemas import Intent

# --------------------------------------------------------------------------- #
# Slot vocabularies
# --------------------------------------------------------------------------- #
VENDORS: list[str] = ["FactSet", "MSCI", "Morningstar", "LSEG", "ISS", "NatureAlpha"]

# Vendor abbreviations / informal forms used to widen surface variety.
VENDOR_ALIASES: dict[str, list[str]] = {
    "FactSet": ["FactSet", "factset", "FDS"],
    "MSCI": ["MSCI", "msci"],
    "Morningstar": ["Morningstar", "mstar", "morningstar"],
    "LSEG": ["LSEG", "Refinitiv", "lseg"],
    "ISS": ["ISS", "iss"],
    "NatureAlpha": ["NatureAlpha", "Nature Alpha", "NatAlpha"],
}

DATASETS: list[str] = [
    "ESG", "pricing", "fundamentals", "factor", "ownership", "ratings",
    "reference", "estimates", "corporate actions", "climate", "holdings",
]

STAGES: list[str] = ["staging", "processing", "ingestion", "landing", "load", "transform"]

BATCHES: list[str] = [
    "ESG_LOAD", "PRICING_EOD", "FUNDAMENTALS_DAILY", "FACTOR_BATCH", "REF_INGEST",
    "OWNERSHIP_LOAD", "RATINGS_DAILY", "ESTIMATES_BATCH", "CLIMATE_LOAD",
]

CONSUMERS: list[str] = [
    "Risk", "Portfolio Management", "Research", "Compliance",
    "Reporting", "Trading", "Data Science",
]

TIMES: list[str] = [
    "9am", "the 9am cutoff", "today's SLA", "the EOD deadline", "the morning cutoff",
    "the 7am window", "in 20 mins", "in 30 minutes", "within the hour", "by noon",
]

SEVERITIES: list[str] = ["P1", "P2", "Sev1", "Sev2", "critical", "urgent", "high priority"]

# --------------------------------------------------------------------------- #
# Templates — keyed by intent. Order is irrelevant; each string is one group.
# Available slots: {vendor} {dataset} {stage} {batch} {consumer} {time} {severity}
# --------------------------------------------------------------------------- #
TEMPLATES: dict[Intent, list[str]] = {
    Intent.BATCH_FAILURE: [
        "{vendor} batch failed during {stage} load",
        "{vendor} {dataset} batch failed in {stage}",
        "{batch} job aborted with a non-zero exit code",
        "The {vendor} {dataset} load crashed halfway through",
        "{vendor} processing job errored out overnight",
        "{batch} failed again, same stack trace as yesterday",
        "Batch failure on {vendor} {dataset} feed",
        "{vendor} ingestion threw an exception during {stage}",
        "Job {batch} terminated unexpectedly",
        "{vendor} pipeline died in the {stage} step",
        "We have a failed batch for {vendor} {dataset}",
        "{vendor} load is in FAILED state",
        "{batch} keeps failing on retry",
        "Exception in the {vendor} {stage} job, batch did not complete",
        "{vendor} {dataset} transform failed validation and aborted",
        "The {stage} step for {vendor} blew up",
        "{vendor} batch errored: connection reset during {stage}",
        "Got a hard failure on {batch} this morning",
        "{vendor} {dataset} processing failed, nothing loaded",
        "Pipeline run for {vendor} ended in error",
        "{batch} crashed, exit status 137 (OOM)",
        "{vendor} feed broke during {stage}",
    ],
    Intent.MISSING_FILE: [
        "{vendor} file has not arrived yet",
        "No {vendor} {dataset} drop in the landing bucket",
        "{vendor} {dataset} file is missing this morning",
        "We never received today's {vendor} file",
        "{vendor} hasn't delivered the {dataset} file",
        "Still waiting on the {vendor} file, nothing in S3",
        "{vendor} {dataset} feed is absent from the inbound folder",
        "No sign of the {vendor} drop yet",
        "Expected {vendor} file is nowhere to be found",
        "{vendor} file did not land in staging",
        "The {dataset} file from {vendor} never showed up",
        "Missing inbound file for {vendor}",
        "{vendor} SFTP folder is empty, no file delivered",
        "Where is the {vendor} {dataset} file? Not in the bucket",
        "{vendor} file count is zero today",
        "No {vendor} {dataset} file received for today's run",
        "{vendor} delivery missing — bucket has no new objects",
        "Haven't seen the {vendor} file come through",
    ],
    Intent.LATE_FILE: [
        "{vendor} feed is running {time} behind",
        "{vendor} {dataset} file is delayed again today",
        "{vendor} file arrived late this morning",
        "{vendor} drop is behind schedule",
        "The {vendor} {dataset} file is later than usual",
        "{vendor} delivery is lagging, expected it by now",
        "{vendor} file came in past the usual time",
        "Slow {vendor} feed today, still trickling in",
        "{vendor} {dataset} is delayed, partial files only",
        "{vendor} running late, ETA unknown",
        "{vendor} file is overdue but not missing",
        "The {vendor} feed is behind by a couple of hours",
        "{vendor} {dataset} arrived well after the window",
        "Late delivery from {vendor} again",
        "{vendor} is dribbling files in slowly today",
        "{vendor} {dataset} file is taking forever to arrive",
        "{vendor} drop delayed, monitoring arrival",
    ],
    Intent.SLA_BREACH: [
        "Will we miss {time}?",
        "Are we going to breach {time}?",
        "We are about to blow {time}",
        "SLA breach imminent for the {vendor} feed",
        "{vendor} {dataset} will breach SLA {time}",
        "Looks like we'll miss {time} for {vendor}",
        "Heads up, {time} is at risk",
        "We breached {time} on the {vendor} feed",
        "SLA at risk: {vendor} {dataset} won't make {time}",
        "Are we still within SLA for {vendor}?",
        "The {vendor} feed just missed its SLA",
        "Cutting it close on {time}, might breach",
        "{vendor} delivery threatens {time}",
        "Is today's SLA going to hold for {vendor}?",
        "We will not make {time}, SLA gone",
        "SLA clock is running out for {vendor} {dataset}",
        "Deadline {time} likely to be missed",
    ],
    Intent.CONSUMER_IMPACT: [
        "Who is impacted by the {vendor} outage?",
        "Which downstream teams lose data if {vendor} fails?",
        "Does the {vendor} delay affect {consumer}?",
        "Is {consumer} impacted by the {vendor} {dataset} issue?",
        "What consumers depend on the {vendor} feed?",
        "Will {consumer} dashboards break without {vendor} data?",
        "Who consumes the {vendor} {dataset} dataset downstream?",
        "Impact assessment: who needs the {vendor} feed today?",
        "Which APIs go stale if {vendor} doesn't load?",
        "How many consumers are affected by the {vendor} problem?",
        "Does this break the {consumer} reports?",
        "Downstream impact of the {vendor} {dataset} failure?",
        "Are any clients affected by the {vendor} delay?",
        "Blast radius of the {vendor} outage on consumers?",
        "Will {consumer} notice the missing {vendor} data?",
        "Who's downstream of the {vendor} {dataset} pipeline?",
        "Which teams should we warn about the {vendor} issue?",
    ],
    Intent.VENDOR_OUTAGE: [
        "{vendor} is reporting a platform outage",
        "{vendor} SFTP endpoint is unreachable on their side",
        "{vendor} status page shows a major incident",
        "{vendor} API is down according to their dashboard",
        "{vendor} confirmed an outage on their end",
        "Looks like {vendor} itself is having an outage",
        "{vendor} servers are not responding, vendor-side issue",
        "{vendor} declared a service disruption",
        "Can't reach {vendor}, their systems appear down",
        "{vendor} is having infrastructure problems upstream",
        "Vendor outage: {vendor} feed source is offline",
        "{vendor} notified us of an outage on their platform",
        "{vendor} delivery channel is down at the source",
        "{vendor} is experiencing a global outage right now",
        "Upstream {vendor} systems are unavailable",
        "{vendor} portal returns 503, vendor-side outage",
    ],
    Intent.SCHEMA_CHANGE: [
        "{vendor} added two new columns to the {dataset} file",
        "Unexpected schema drift in the {vendor} {dataset} feed",
        "{vendor} changed the {dataset} file layout",
        "Column types changed in the {vendor} feed",
        "{vendor} dropped a field we depend on",
        "Schema mismatch on the {vendor} {dataset} load",
        "{vendor} renamed several columns without notice",
        "New fields appeared in the {vendor} file",
        "{vendor} {dataset} header doesn't match the contract",
        "Schema validation failed: {vendor} structure changed",
        "{vendor} altered the delimiter / format of the file",
        "Breaking schema change in the {vendor} feed",
        "{vendor} {dataset} now has extra unexpected columns",
        "The {vendor} file structure is different today",
        "{vendor} changed a column from string to numeric",
        "Schema for {vendor} {dataset} no longer matches mapping",
    ],
    Intent.DATA_QUALITY_ISSUE: [
        "{vendor} factor values look like garbage today",
        "Half the rows in the {vendor} {dataset} feed are null",
        "{vendor} {dataset} has duplicate records",
        "Values out of range in the {vendor} feed",
        "{vendor} data looks corrupted this morning",
        "DQ checks failing on the {vendor} {dataset} load",
        "Lots of nulls in the {vendor} file today",
        "{vendor} {dataset} prices are clearly wrong",
        "Row counts for {vendor} are way off from yesterday",
        "{vendor} feed has malformed records",
        "Negative values where there shouldn't be any in {vendor} data",
        "{vendor} {dataset} failed quality validation",
        "Suspicious spike in nulls for the {vendor} feed",
        "{vendor} data integrity looks compromised",
        "Bad data in the {vendor} {dataset} partition",
        "{vendor} numbers don't reconcile, data quality issue",
    ],
    Intent.RETRY_BATCH: [
        "Can I rerun this pipeline?",
        "Please retry the {vendor} {stage} batch",
        "Can we re-trigger {batch}?",
        "Kick off the {vendor} batch again",
        "Retry the failed {vendor} {dataset} load",
        "Re-run {batch} please",
        "Should I retry the {vendor} job?",
        "Let's rerun the {vendor} feed",
        "Resubmit the {batch} job",
        "Can you trigger a retry on {vendor}?",
        "Restart the failed batch for {vendor}",
        "Please re-process the {vendor} {dataset} file",
        "Run the {vendor} batch one more time",
        "Retry {batch} from the last checkpoint",
        "Re-execute the {vendor} {stage} step",
        "Trigger another run of the {vendor} load",
    ],
    Intent.RESTART_PIPELINE: [
        "Restart the {vendor} processing pipeline",
        "Bounce the ingestion service please",
        "Can we restart the {dataset} pipeline?",
        "Please restart the pipeline for {vendor}",
        "Reboot the {vendor} ingestion workers",
        "Cycle the {vendor} pipeline",
        "Bring the {vendor} pipeline down and back up",
        "Restart the {stage} service",
        "We need to restart the whole {vendor} flow",
        "Recycle the pipeline pods for {vendor}",
        "Stop and start the {vendor} {dataset} pipeline",
        "Please bounce the {vendor} processing service",
        "Restart the orchestrator for the {vendor} feed",
        "Cold restart the {vendor} pipeline",
        "Kill and relaunch the {vendor} ingestion job",
    ],
    Intent.ROOT_CAUSE_REQUEST: [
        "Why did the {vendor} batch fail?",
        "Need an RCA for last night's {vendor} outage",
        "What caused the {vendor} {dataset} failure?",
        "Can you find the root cause of the {vendor} issue?",
        "Why is the {vendor} feed broken?",
        "What's the reason behind the {vendor} delay?",
        "Root cause for the {batch} failure?",
        "Why did {vendor} miss the SLA?",
        "Looking for the RCA on the {vendor} incident",
        "Explain why the {vendor} {dataset} load broke",
        "What went wrong with the {vendor} pipeline?",
        "Why are there nulls in the {vendor} feed?",
        "Get me the post-mortem for the {vendor} outage",
        "What's the underlying cause of the {vendor} problem?",
        "Why did {batch} crash?",
    ],
    Intent.STATUS_REQUEST: [
        "What's the status of the {vendor} load?",
        "Has the {vendor} feed finished yet?",
        "Where are we with the {vendor} {dataset} batch?",
        "Is the {vendor} pipeline done?",
        "Status of {batch}?",
        "Did the {vendor} {stage} job complete?",
        "How's the {vendor} feed looking right now?",
        "Is the {vendor} data loaded yet?",
        "Give me an update on the {vendor} pipeline",
        "Current state of the {vendor} {dataset} load?",
        "Has {batch} run today?",
        "What's the progress on the {vendor} ingestion?",
        "Is everything green for {vendor}?",
        "Any update on the {vendor} feed status?",
        "Did the {vendor} {dataset} file process successfully?",
    ],
    Intent.ESCALATION_REQUIRED: [
        "Escalate this to the on-call lead now",
        "Page the platform team, this is {severity}",
        "We need to escalate the {vendor} incident",
        "Raise this {vendor} issue to {severity}",
        "Get the incident manager on this {vendor} problem",
        "Escalate the {vendor} {dataset} failure immediately",
        "This needs to go to L2 support now",
        "Wake up on-call for the {vendor} outage",
        "Bump the {vendor} ticket to {severity}",
        "Time to escalate, {vendor} is still down",
        "Loop in the duty manager for the {vendor} issue",
        "Declare a {severity} incident for {vendor}",
        "Escalate to engineering, {vendor} pipeline is stuck",
        "Page the on-call SRE about {vendor}",
        "This {vendor} situation warrants escalation",
    ],
    Intent.NOTIFICATION_REQUEST: [
        "Notify the consumers about the {vendor} delay",
        "Send a heads-up to the {consumer} team",
        "Let {consumer} know the {vendor} feed is late",
        "Email the {consumer} desk about the {vendor} issue",
        "Please alert downstream teams about {vendor}",
        "Post an update to the ops channel about {vendor}",
        "Send a notification that the {vendor} feed is delayed",
        "Inform {consumer} that {vendor} data is unavailable",
        "Broadcast the {vendor} outage to all consumers",
        "Message {consumer} regarding the {vendor} {dataset} problem",
        "Notify stakeholders of the {vendor} SLA risk",
        "Drop a note to {consumer} about the {vendor} delay",
        "Send comms about the {vendor} incident",
        "Ping {consumer} that the {vendor} load failed",
        "Update the status page for the {vendor} issue",
    ],
    Intent.RUNBOOK_REQUEST: [
        "Send me the runbook for {vendor} failures",
        "What's the SOP when a {vendor} file is missing?",
        "Where's the runbook for the {vendor} pipeline?",
        "Do we have a procedure for {vendor} outages?",
        "Pull up the {vendor} {dataset} runbook",
        "How do I handle a {vendor} batch failure? Runbook?",
        "Link me the playbook for {vendor} SLA breaches",
        "Is there documented steps for the {vendor} feed?",
        "Share the standard operating procedure for {vendor}",
        "Need the runbook for restarting the {vendor} pipeline",
        "What does the runbook say about {vendor} schema changes?",
        "Find me the ops guide for {vendor} issues",
        "Runbook for {vendor} data quality problems?",
        "Show the recovery steps for the {vendor} {dataset} load",
        "Where are the {vendor} troubleshooting docs?",
    ],
}


def template_count() -> dict[Intent, int]:
    """Return the number of templates defined per intent (used by tests)."""
    return {intent: len(tmpls) for intent, tmpls in TEMPLATES.items()}
