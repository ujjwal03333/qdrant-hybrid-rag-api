# Platform handbook (synthetic eval fixture, written for this repo)

## Deployments

Production deploys run from the main branch through the release pipeline. Each deploy builds a container image, runs database migrations, and shifts traffic gradually over ten minutes. A deploy is rolled back automatically if the error rate rises above two percent during the traffic shift.

## Rollbacks

To roll back by hand, open the release dashboard and choose the previous green release. Rolling back does not undo database migrations, so every migration must be backward compatible with the previous release.

## On-call

The on-call engineer is paged for SEV1 and SEV2 incidents. SEV1 means customers cannot log in or pay; acknowledge a SEV1 page within five minutes. SEV3 incidents are handled the next business day.

## Error code E4021

E4021 means the payment provider rejected the webhook signature. Rotate the webhook secret in the provider console and update PAYMENTS_WEBHOOK_SECRET in the secrets manager. Do not disable signature checks.

## Access requests

Production database access is granted for four hours at a time through the access portal. Requests need approval from a team lead. Access is logged and reviewed weekly by the security team.

## Feature flags

New features ship behind feature flags. Flags are created in the flag service with an owner and an expiry date. Remove a flag within thirty days of the feature reaching one hundred percent of users.

## Data retention

Application logs are kept for thirty days. Audit logs are kept for one year. Customer uploads are deleted ninety days after an account is closed.

## Cost alerts

The finance channel receives a cost alert when monthly cloud spend is forecast to exceed budget by more than ten percent. GPU instances must be tagged with a project code or they are stopped after twenty four hours.

## Embedding service

The embedding service turns text into vectors for semantic search. It batches requests in groups of sixty four and caches vectors by content hash, so re-embedding unchanged documents is free.

## Vacation policy

Employees accrue two vacation days per month. Unused days roll over up to a maximum of ten days into the next year.
