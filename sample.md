# Senior Distributed Systems Engineer - Event Streaming Platform

## The role

Own the design and operation of an event streaming platform that moves business events between services. The platform must remain correct when producers retry, consumers restart, messages arrive out of order, a broker becomes unavailable, or a deployment is rolled back. This is a hands-on engineering role: you will make architecture decisions, implement critical paths, investigate production failures, and explain the tradeoffs to other engineers.

The system should be designed for sustained traffic of 50,000 events per second, short bursts at three times that rate, and recovery from a regional interruption without silently losing accepted events. These figures are design targets for this sample role, not claims about an existing production system. Candidates should be able to turn them into a capacity model and state which assumptions would need measurement before launch.

## What you will do

- Define event contracts, ownership, retention periods, replay rules, and compatibility guarantees. Document which events are facts that cannot be rewritten and which are derived views that can be rebuilt.
- Design producer and consumer behavior for retries, duplicate delivery, poison messages, delayed messages, and partial failures. Specify the point at which a write is considered accepted and how that claim is verified after a crash.
- Build a migration plan for changing event schemas and partition keys while old and new service versions run at the same time. Include rollback and backfill procedures.
- Set measurable service level objectives for ingestion latency, consumer lag, availability, and data correctness. Create alerts that distinguish customer impact from transient noise.
- Lead incident analysis. Use logs, metrics, traces, and event identifiers to reconstruct a failure timeline, identify the violated invariant, and ship a fix that prevents recurrence.
- Review designs and code for failure modes, operational cost, security boundaries, and testability. Mentor engineers by making the reasoning behind a decision explicit.

## Required expertise

### Distributed systems and delivery guarantees

- Deep knowledge of distributed systems: partial failure, consistency, replication, leader changes, backpressure, and the limits of exactly-once claims across independently committed systems.
- Ability to explain when at-least-once delivery plus idempotent processing is sufficient, when ordering must be preserved, and when a transaction or reconciliation process is needed.
- Experience designing recovery after a long outage, including replay rate limits, state rebuilding, and verification that the recovered projection agrees with the source of truth.

### Event streaming

- Production experience with Apache Kafka. You should understand partition assignment, consumer groups, offset commits, producer acknowledgements, retention, compaction, and the consequences of changing partition counts or keys.
- Ability to size a topic from event rate, average and peak payload size, replication factor, retention period, and expected replay traffic. Explain the operational bottleneck you would test first rather than quoting a theoretical maximum throughput.
- Experience with schema evolution and a compatibility policy. You should be able to describe how old consumers behave when a new producer adds, removes, or changes a field.

### Data and implementation

- Strong Python and Golang engineering skills, including concurrency control, bounded queues, cancellation, resource cleanup, and tests that exercise failure paths.
- Strong PostgreSQL knowledge: transactions, isolation levels, indexes, query plans, write amplification, and the transactional outbox pattern for publishing changes without a dual-write gap.
- Ability to build idempotency keys and deduplication windows that survive process restarts. Explain what happens when the deduplication state expires but a very old event is replayed.

### Runtime and operations

- Hands-on experience with Linux, Docker, and Kubernetes. You should understand graceful shutdown, readiness and liveness probes, resource limits, rolling deployments, and how a consumer avoids losing work during termination.
- Experience using Prometheus and Grafana to measure throughput, error rates, consumer lag, saturation, and the age of the oldest unprocessed event. Alerts should point to a response, not simply report that a metric changed.
- Ability to trace a single event through multiple services without logging secrets or personal data. You should know how to preserve correlation identifiers across asynchronous boundaries.
- Experience making least-privilege access and encryption choices for event data, with a clear plan for credential rotation and retention or deletion requirements.

## Preferred experience

- Terraform for reproducible infrastructure changes and reviewable rollback plans.
- Amazon Web Services for operating managed messaging, compute, and storage across availability zones.
- Redis for short-lived coordination or caching, with a clear explanation of why it must not become the sole record of accepted events.
- gRPC for internal service interfaces where explicit contracts and deadlines matter.

## What a strong technical discussion should cover

We will present a scenario in which a producer commits an order to its database, times out while publishing the corresponding event, and then retries. A consumer applies the event but crashes before committing its offset. Walk through every possible duplicate or missing-event path. Propose a design that makes the business outcome correct, identify the remaining failure modes, and describe the tests and operational signals that would give you confidence in the design.

We will also ask you to diagnose a rising consumer backlog during a deployment. Explain how you would separate a producer spike from slow processing, hot partitions, broker throttling, and repeated poison messages. Your answer should include immediate mitigation, a safe recovery plan, and the evidence you would collect before changing the architecture.
