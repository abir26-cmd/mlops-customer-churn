"""
Deploy and schedule the machine learning pipelines with Prefect.
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    code_flow,
)

if __name__ == "__main__":
    # Daily schedule: 08:00 Tunisia time
    daily_schedule = CronSchedule(
        cron="0 8 * * *",
        timezone="Africa/Tunis",
    )

    # Main pipeline: runs automatically every day
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[daily_schedule],
    )

    # Other deployments: available for manual execution
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
    )

    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
    )

    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code",
    )

    # Start the Prefect runner
    serve(
        all_deployment,
        train_deployment,
        evaluate_deployment,
        code_deployment,
    )
