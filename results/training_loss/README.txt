Team 8 — training and validation loss plots

Source: Team8_Training_Configuration_Evidence.zip. All runs ended at epoch 15. Minimum validation loss is marked; this is not necessarily the deployed checkpoint.

For CSV logs, training and validation losses are the recorded epoch-level values. For JSON Trainer logs, training values are means of logged loss intervals assigned to the epoch in which the interval ended (ceil(epoch)); these are approximations to epoch means because some intervals cross epoch boundaries. Validation values are directly recorded at each epoch.

No interpolation, smoothing, or invented losses. Each chart uses its own vertical scale.