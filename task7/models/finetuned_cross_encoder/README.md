---
tags:
- sentence-transformers
- cross-encoder
- reranker
- generated_from_trainer
- dataset_size:411
- loss:BinaryCrossEntropyLoss
base_model: cross-encoder/ms-marco-MiniLM-L6-v2
pipeline_tag: text-ranking
library_name: sentence-transformers
---

# CrossEncoder based on cross-encoder/ms-marco-MiniLM-L6-v2

This is a [Cross Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html) model finetuned from [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) using the [sentence-transformers](https://www.SBERT.net) library. It computes scores for pairs of texts, which can be used for text reranking and semantic search.

## Model Details

### Model Description
- **Model Type:** Cross Encoder
- **Base model:** [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) <!-- at revision 233902d25c440f23af6f7d6e94d2946bac0bee0a -->
- **Maximum Sequence Length:** 512 tokens
- **Number of Output Labels:** 1 label
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Cross Encoder Documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Cross Encoders on Hugging Face](https://huggingface.co/models?library=sentence-transformers&other=cross-encoder)

### Full Model Architecture

```
CrossEncoder(
  (0): Transformer({'transformer_task': 'sequence-classification', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'logits'}}, 'module_output_name': 'scores', 'architecture': 'BertForSequenceClassification'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import CrossEncoder

# Download from the 🤗 Hub
model = CrossEncoder("cross_encoder_model_id")
# Get scores for pairs of inputs
pairs = [
    ['What is the primary product category of the tender?', "and Commissioning Searched String: Supply and Fitment of Pressure Vessel Package No 4 - Atal Tinkering Lab of Niti Aayog Power Supply and Accessories and Safety Equipment, Revolving Chair (V5), Abrasion cum Pilling Tester - Martindale Type (Textile), Chlorinated Polyvinyl Chloride (CPVC) Pipes for Potable Hot and Cold Water Distribution Supplies (V2) as per IS 15778, Jetting, Grabbing and Rodding machine, Triple Quadrupole LCMS System for contaminant analysis in Food and Dairy Products, PE-AL-PE Composite Pressure Pipes for बड सं0या/Bid Number: GEM/2026/B/8019769 1दनांक /Dated: 29-09-2026 बड द'तावेज़ / Bid Document 1 / 14"],
    ['What is the bid offer validity period from the bid end date?', 'failing which no purchase preference shall be granted. In case the bid value is more than Rs 10 Crore, the declaration relating to percentage of local content shall be certified by the statutory auditor or cost auditor, if the OEM is a company and by a practicing cost accountant or a chartered accountant for OEMs other than companies as per the Public Procurement (preference to Make-in -India) order 2017 dated 04.06.2020. Only Class-I and Class-II Local suppliers as per MII order dated 4.6.2020 will be eligible to bid. Non - Local suppliers as per MII order dated 04.06.2020 are not eligible to participate. However, eligible micro and small enterprises will be allowed to participate .The buyers are advised to refer the OM No.F.1/4/2021-PPD dated 18.05.2023. OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017 and its subsequent Orders/Notifications issued by concerned Ministry .Benefits of MSE will be allowed only if seller/service provider is validated on-line in GeM profile as well as validated and approved by Buyer after evaluation of documents submitted. 9. Purchase preference to Micro and Small Enterprises (MSEs): Purchase preference will be given to MSEs having valid Udyam Certificate and whose credentials are validated online through Udyam Registration portal as defined in Public Procurement Policy for Micro and Small Enterprises (MSEs) Order, 2012 dated 23.03.2012 issued by Ministry of Micro, Small and Medium Enterprises and its subsequent Orders/Notifications issued by concerned Ministry. If the bidder wants to avail themselves of the Purchase preference, the bidder must be the manufacturer / OEM of the offered product on GeM. In respect of bid for Services, the bidder must be the Service provider of the offered Service. Traders are excluded from the purview'],
    ['What is the total quantity of Spinal Needles required under the tender?', "ववरण/Speciﬁcation विशY का नाम /Specification Name बड के िलए आवNयक अनुमत मूWय /Bid Requirement (Allowed Values) PRODUCT INFORMATION Point of Needle Quincke Bevel Length of Cannula (mm) 90 mm Needle Size (G) 25G PACKAGING Number of Pieces per Pack 1 Additional Specification Parameters - Spinal Needle Conforming To IS 7350 ( 200 packet ) Specification Parameter Name Bid Requirement (Allowed Values) DISPOSABLE STERILE SPINAL NEEDLE 25 G DISPOSABLE STERILE SPINAL NEEDLE 25 G * Bidders offering must also comply with the additional specification parameters mentioned above. परेषती/Sरपो?टgग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 9.सं./S.N o. परेषती/Sरपो?टgग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********JALANDHAR CITY 200 28 Spinal Needle Conforming To IS 7350 ( 460 packet ) (9मशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के dप म@ अह%ता 8ाe करने के िलए आवNयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विशYयाँ /Technical Specifications * जेम केटेगर विशY के अनुसार / As per GeM Category Speciﬁcation ववरण/Speciﬁcation विशY का नाम /Specification Name बड के िलए आवNयक अनुमत मूWय /Bid Requirement (Allowed Values) PRODUCT INFORMATION Point of Needle Quincke Bevel Length of Cannula (mm) 90 mm Needle Size (G) 26G PACKAGING Number of Pieces per Pack 1 5 / 9"],
    ['What is the maximum percentage of bid quantity eligible for Make in India purchase preference?', ":ाथिमकता, य=द उनका मूXय L1+X% तक क सीमा मK है / Purchase Preference to MII sellers availabele upto price within L1+X% 20 मेक इन इं=डया खरद मK :ाथिमकता के िलए बड क मा ा का अिधकतम :ितशत / Maximum Percentage of Bid quantity for MII purchase preference 50 साव%जिनक खरद (मेक-इन-इं=डया को :ाथिमकता) आदेश 2017 के अनुसार केवल Gलास 1/Gलास 2 के 'थानीय आपूित%कता%ओं को ह भागीदार क अनुमित है =दनांक 16.09.2020 (समय-समय पर संशोिधत एवं लागू) / Allow participation only from Class 1/Class 2 local suppliers as per the Public procurement(Preference to Make-in-india) order 2017 date 16.09.2020(as amended and applicable time to time) Yes, in compliance with the MII ORDER : DPIIT Order(as amended and applicable time to time) एमएसई खरद वरयता/MSE Purchase Preference 3 / 9"],
    ['What is the minimum average annual turnover required from the bidder for the last three financial years?', 'system shall provide function to calculate the cost of each equipment by formula indicated below includingCMC and then show the inter-se-ranking of the bidders. The following are the variables (i) Number of years for which CMC required. (ii) Number of years of product warranty The formula for calculating total cost including CMC charges shall be as under: Total Cost for evaluation= C+C*{(A1/100)/(1.10^n)+(A2/100)/(1.10^n+1)+(A3/100)/(1.10^n+2)+(A4/100)/(1.10^n+3)+ (A5/100)/(1.10^n+4)} and so on C – Cost for equipment quoted and n shall be number of years of product warranty specified. If 2 year warranty specified, n shall be2 and if 5 year warranty specified, n shall be 5. A1,A2, A3, A4& A5shall depend on how many years CMC selected. For3 yearCMC, only A1,A2 and A3 factors are to be taken into account and A4 and A5 will not be applicable. 8.4.CMC charges offered for each subsequent year should be same or higher than preceding year. 8.5.The CMC charges shall be offered within range of 3 to up to 50% of cost of equipment as defined by buyer. 9.Since CMC charges are to be paid only later for each year during CMC period,applicable performance guarantee amount after placement of contract shall be based on the cost of equipment excluding the cost of CMC Charges. 10.Performance bank guarantee applicable for CMC is to be submitted at start of the CMC and shall be applicable between 2.5% to 10% as specified in bid on total CMC Charges.The PBG submitted after award of contract shall be released only after new PBG for the CMC period is submitted and accepted by buyer/consignee after due verification.Bank guarantee for CMC is to remain valid till completion of CMC period plus one year. The bank guarantee for CMC shall be submitted to buyer directly. In case, seller fails to submit the PBG or does not'],
]
scores = model.predict(pairs)
print(scores)
# [-10.5963  -8.0284  -2.0671   3.8373  -8.5922]

# Or rank different texts based on similarity to a single text
ranks = model.rank(
    'What is the primary product category of the tender?',
    [
        "and Commissioning Searched String: Supply and Fitment of Pressure Vessel Package No 4 - Atal Tinkering Lab of Niti Aayog Power Supply and Accessories and Safety Equipment, Revolving Chair (V5), Abrasion cum Pilling Tester - Martindale Type (Textile), Chlorinated Polyvinyl Chloride (CPVC) Pipes for Potable Hot and Cold Water Distribution Supplies (V2) as per IS 15778, Jetting, Grabbing and Rodding machine, Triple Quadrupole LCMS System for contaminant analysis in Food and Dairy Products, PE-AL-PE Composite Pressure Pipes for बड सं0या/Bid Number: GEM/2026/B/8019769 1दनांक /Dated: 29-09-2026 बड द'तावेज़ / Bid Document 1 / 14",
        'failing which no purchase preference shall be granted. In case the bid value is more than Rs 10 Crore, the declaration relating to percentage of local content shall be certified by the statutory auditor or cost auditor, if the OEM is a company and by a practicing cost accountant or a chartered accountant for OEMs other than companies as per the Public Procurement (preference to Make-in -India) order 2017 dated 04.06.2020. Only Class-I and Class-II Local suppliers as per MII order dated 4.6.2020 will be eligible to bid. Non - Local suppliers as per MII order dated 04.06.2020 are not eligible to participate. However, eligible micro and small enterprises will be allowed to participate .The buyers are advised to refer the OM No.F.1/4/2021-PPD dated 18.05.2023. OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017 and its subsequent Orders/Notifications issued by concerned Ministry .Benefits of MSE will be allowed only if seller/service provider is validated on-line in GeM profile as well as validated and approved by Buyer after evaluation of documents submitted. 9. Purchase preference to Micro and Small Enterprises (MSEs): Purchase preference will be given to MSEs having valid Udyam Certificate and whose credentials are validated online through Udyam Registration portal as defined in Public Procurement Policy for Micro and Small Enterprises (MSEs) Order, 2012 dated 23.03.2012 issued by Ministry of Micro, Small and Medium Enterprises and its subsequent Orders/Notifications issued by concerned Ministry. If the bidder wants to avail themselves of the Purchase preference, the bidder must be the manufacturer / OEM of the offered product on GeM. In respect of bid for Services, the bidder must be the Service provider of the offered Service. Traders are excluded from the purview',
        "ववरण/Speciﬁcation विशY का नाम /Specification Name बड के िलए आवNयक अनुमत मूWय /Bid Requirement (Allowed Values) PRODUCT INFORMATION Point of Needle Quincke Bevel Length of Cannula (mm) 90 mm Needle Size (G) 25G PACKAGING Number of Pieces per Pack 1 Additional Specification Parameters - Spinal Needle Conforming To IS 7350 ( 200 packet ) Specification Parameter Name Bid Requirement (Allowed Values) DISPOSABLE STERILE SPINAL NEEDLE 25 G DISPOSABLE STERILE SPINAL NEEDLE 25 G * Bidders offering must also comply with the additional specification parameters mentioned above. परेषती/Sरपो?टgग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 9.सं./S.N o. परेषती/Sरपो?टgग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********JALANDHAR CITY 200 28 Spinal Needle Conforming To IS 7350 ( 460 packet ) (9मशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के dप म@ अह%ता 8ाe करने के िलए आवNयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विशYयाँ /Technical Specifications * जेम केटेगर विशY के अनुसार / As per GeM Category Speciﬁcation ववरण/Speciﬁcation विशY का नाम /Specification Name बड के िलए आवNयक अनुमत मूWय /Bid Requirement (Allowed Values) PRODUCT INFORMATION Point of Needle Quincke Bevel Length of Cannula (mm) 90 mm Needle Size (G) 26G PACKAGING Number of Pieces per Pack 1 5 / 9",
        ":ाथिमकता, य=द उनका मूXय L1+X% तक क सीमा मK है / Purchase Preference to MII sellers availabele upto price within L1+X% 20 मेक इन इं=डया खरद मK :ाथिमकता के िलए बड क मा ा का अिधकतम :ितशत / Maximum Percentage of Bid quantity for MII purchase preference 50 साव%जिनक खरद (मेक-इन-इं=डया को :ाथिमकता) आदेश 2017 के अनुसार केवल Gलास 1/Gलास 2 के 'थानीय आपूित%कता%ओं को ह भागीदार क अनुमित है =दनांक 16.09.2020 (समय-समय पर संशोिधत एवं लागू) / Allow participation only from Class 1/Class 2 local suppliers as per the Public procurement(Preference to Make-in-india) order 2017 date 16.09.2020(as amended and applicable time to time) Yes, in compliance with the MII ORDER : DPIIT Order(as amended and applicable time to time) एमएसई खरद वरयता/MSE Purchase Preference 3 / 9",
        'system shall provide function to calculate the cost of each equipment by formula indicated below includingCMC and then show the inter-se-ranking of the bidders. The following are the variables (i) Number of years for which CMC required. (ii) Number of years of product warranty The formula for calculating total cost including CMC charges shall be as under: Total Cost for evaluation= C+C*{(A1/100)/(1.10^n)+(A2/100)/(1.10^n+1)+(A3/100)/(1.10^n+2)+(A4/100)/(1.10^n+3)+ (A5/100)/(1.10^n+4)} and so on C – Cost for equipment quoted and n shall be number of years of product warranty specified. If 2 year warranty specified, n shall be2 and if 5 year warranty specified, n shall be 5. A1,A2, A3, A4& A5shall depend on how many years CMC selected. For3 yearCMC, only A1,A2 and A3 factors are to be taken into account and A4 and A5 will not be applicable. 8.4.CMC charges offered for each subsequent year should be same or higher than preceding year. 8.5.The CMC charges shall be offered within range of 3 to up to 50% of cost of equipment as defined by buyer. 9.Since CMC charges are to be paid only later for each year during CMC period,applicable performance guarantee amount after placement of contract shall be based on the cost of equipment excluding the cost of CMC Charges. 10.Performance bank guarantee applicable for CMC is to be submitted at start of the CMC and shall be applicable between 2.5% to 10% as specified in bid on total CMC Charges.The PBG submitted after award of contract shall be released only after new PBG for the CMC period is submitted and accepted by buyer/consignee after due verification.Bank guarantee for CMC is to remain valid till completion of CMC period plus one year. The bank guarantee for CMC shall be submitted to buyer directly. In case, seller fails to submit the PBG or does not',
    ]
)
# [{'corpus_id': ..., 'score': ...}, {'corpus_id': ..., 'score': ...}, ...]
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 411 training samples
* Columns: <code>sentence_0</code>, <code>sentence_1</code>, and <code>label</code>
* Approximate statistics based on the first 100 samples:
  |          | sentence_0                                                                         | sentence_1                                                                          | label                                                          |
  |:---------|:-----------------------------------------------------------------------------------|:------------------------------------------------------------------------------------|:---------------------------------------------------------------|
  | type     | string                                                                             | string                                                                              | float                                                          |
  | modality | text                                                                               | text                                                                                |                                                                |
  | details  | <ul><li>min: 11 tokens</li><li>mean: 17.39 tokens</li><li>max: 22 tokens</li></ul> | <ul><li>min: 5 tokens</li><li>mean: 380.54 tokens</li><li>max: 512 tokens</li></ul> | <ul><li>min: 0.0</li><li>mean: 0.05</li><li>max: 1.0</li></ul> |
* Samples:
  | sentence_0                                                                           | sentence_1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | label            |
  |:-------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|
  | <code>What is the primary product category of the tender?</code>                     | <code>and Commissioning Searched String: Supply and Fitment of Pressure Vessel Package No 4 - Atal Tinkering Lab of Niti Aayog Power Supply and Accessories and Safety Equipment, Revolving Chair (V5), Abrasion cum Pilling Tester - Martindale Type (Textile), Chlorinated Polyvinyl Chloride (CPVC) Pipes for Potable Hot and Cold Water Distribution Supplies (V2) as per IS 15778, Jetting, Grabbing and Rodding machine, Triple Quadrupole LCMS System for contaminant analysis in Food and Dairy Products, PE-AL-PE Composite Pressure Pipes for बड सं0या/Bid Number: GEM/2026/B/8019769 1दनांक /Dated: 29-09-2026 बड द'तावेज़ / Bid Document 1 / 14</code>                                                                                                                                                                                                                                                                                                                                                                                        | <code>0.0</code> |
  | <code>What is the bid offer validity period from the bid end date?</code>            | <code>failing which no purchase preference shall be granted. In case the bid value is more than Rs 10 Crore, the declaration relating to percentage of local content shall be certified by the statutory auditor or cost auditor, if the OEM is a company and by a practicing cost accountant or a chartered accountant for OEMs other than companies as per the Public Procurement (preference to Make-in -India) order 2017 dated 04.06.2020. Only Class-I and Class-II Local suppliers as per MII order dated 4.6.2020 will be eligible to bid. Non - Local suppliers as per MII order dated 04.06.2020 are not eligible to participate. However, eligible micro and small enterprises will be allowed to participate .The buyers are advised to refer the OM No.F.1/4/2021-PPD dated 18.05.2023. OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017 and its subsequent...</code> | <code>0.0</code> |
  | <code>What is the total quantity of Spinal Needles required under the tender?</code> | <code>ववरण/Speciﬁcation विशY का नाम /Specification Name बड के िलए आवNयक अनुमत मूWय /Bid Requirement (Allowed Values) PRODUCT INFORMATION Point of Needle Quincke Bevel Length of Cannula (mm) 90 mm Needle Size (G) 25G PACKAGING Number of Pieces per Pack 1 Additional Specification Parameters - Spinal Needle Conforming To IS 7350 ( 200 packet ) Specification Parameter Name Bid Requirement (Allowed Values) DISPOSABLE STERILE SPINAL NEEDLE 25 G DISPOSABLE STERILE SPINAL NEEDLE 25 G * Bidders offering must also comply with the additional specification parameters mentioned above. परेषती/Sरपो?टgग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 9.सं./S.N o. परेषती/Sरपो?टgग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********JALANDHAR CITY 200 28 Spinal Needle Conforming To IS 7350 ( 460 packet ) (9मशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के dप म@ अह%ता 8ाe करने के िलए आवNयक/Minimum 50% and 20% Local Content required for qualify...</code> | <code>0.0</code> |
* Loss: [<code>BinaryCrossEntropyLoss</code>](https://sbert.net/docs/package_reference/cross_encoder/losses.html#binarycrossentropyloss) with these parameters:
  ```json
  {
      "activation_fn": "torch.nn.modules.linear.Identity",
      "pos_weight": null
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 16
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 5e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 16
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Time
- **Training**: 22.8 seconds

### Framework Versions
- Python: 3.13.18
- Sentence Transformers: 5.7.0
- Transformers: 5.24.1
- PyTorch: 2.14.1+cu130
- Accelerate: 1.16.0
- Datasets: 5.0.1
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker): the end-to-end guide for training or finetuning Cross Encoder (reranker) models.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video reranker models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): training multimodal Cross Encoders.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->