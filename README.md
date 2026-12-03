# SkinCare.ai

## Face scan model on Cloud Run

The app can load its face scan model from Cloud Storage at startup. Set
`SKIN_SCAN_MODEL_GCS_URI` to the model's `gs://bucket/object` path, and grant
the Cloud Run service account the `roles/storage.objectViewer` role on that
bucket. Use at least 2 GiB of Cloud Run memory.

Upload the model from a checkout with Git LFS enabled:

```powershell
git lfs pull
gcloud storage cp back-end\skin_defect_detection_model_augmented.h5 gs://BUCKET_NAME/models/skin_defect_detection_model_augmented.h5
```

Grant that Cloud Run service account access to the bucket:

```powershell
gcloud storage buckets add-iam-policy-binding gs://BUCKET_NAME --member=serviceAccount:SERVICE_ACCOUNT_EMAIL --role=roles/storage.objectViewer
```

Configure the service account, memory, and model object:

```powershell
gcloud run services update SERVICE_NAME --region REGION --service-account SERVICE_ACCOUNT_EMAIL --memory 2Gi --update-env-vars SKIN_SCAN_MODEL_GCS_URI=gs://BUCKET_NAME/models/skin_defect_detection_model_augmented.h5
```

Verify the deployment by checking `/health` for `"face_scan_model_loaded": true`.
