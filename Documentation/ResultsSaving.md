# Results Saving
This section describes the saving of results at the end of the ARTS pipeline (lines 2236–2283). The following files are saved in the `TrainedModel/` directory:
- `ARTS_finetuned_best.pth`: The best model state from Phase 3
- `ARTS_pretrained.pth`: The pre-trained encoder
- `ARTS_dictionary.pkl`: The normalization statistics
- `ARTS_results.pkl`: Contains the number of repetitions, number of shots, F1/Recall/AUC per repetition, means ± standard deviations, best repetition, and configuration of the phases
The `ARTS_results.pkl` file also includes `phase_config`, which contains the sizes of the pools and the types of attacks seen in pre-training and few-shot phases, useful for subsequent analyses
Finally, the `fewshot_progress.pkl` file is removed, as the run is completed and the resume cache is no longer needed. The process concludes with the message "ARTS Training Pipeline Completed".