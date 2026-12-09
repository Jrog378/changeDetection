# Literature review: building damage change detection with vision-language models (Hurricane Ian, Fort Myers Beach)

GGS 662 (Agentic GeoAI). These are review notes and verified references for the student's own paper.
Compiled 2026-12-01.

**How each reference was checked.** Every reference below was checked against a primary record. For arXiv items this was the arXiv abstract page (title, full author list, submission date and comments field). For journal or proceedings items it was the Crossref record for the DOI (title, authors, journal, volume and pages). The one non-paper source (the Fuyu-8B blog post) was checked against the publisher's page.

**PDF marker.** `[PDF]` means an open-access copy (arXiv, or the authors' arXiv preprint of a journal paper) is saved in `literature/` as `Author et al. YEAR. Title.pdf`. `[no PDF]` means no legal open copy was downloaded.

**Citing arXiv items.** Where a venue is stated, it comes from the arXiv comments field or from Crossref. Otherwise the item is cited as an arXiv preprint. Before submission, check whether newer proceedings versions exist (for example DINOv2 in TMLR, GeoChat in CVPR 2024, Eyes Wide Shut in CVPR 2024). Those venues were not verified here, so they are not asserted.

**Not cited.** The HOT xBD-trained damage model (DINOv3-SAT + UperNet) used as the project's zero-shot baseline has no paper that I could find or verify. Searches turned up only unrelated theses. Cite it as software or a model card (repository URL, version or commit, access date), not as a paper.

---

## Theme 1. Building damage assessment from satellite imagery

**Synthesis.** Building damage assessment (BDA) was standardised by xBD and the xView2 challenge (Gupta et al., 2019). These introduced pre/post Maxar pairs, building polygons and the four-level Joint Damage Scale (no / minor / major damage / destroyed), which is the same scale our CRASAR-U-DROIDs labels use. The leading supervised methods are two-stage or multitask Siamese networks: localise buildings, then classify damage from fused bi-temporal features. Examples are ChangeOS's object-based semantic change detection (Zheng et al., 2021) and BDANet's cross-directional attention (Shen et al., 2022).

Three problems recur:
- **Minor and major damage are hard to separate** and are under-represented.
- **Models do not generalise across events.** In-distribution scores do not predict performance on a new disaster (Benson & Ecker, 2020). On new events, more complex architectures and geospatial foundation models give little advantage (Dietrich et al., 2025).
- **Recent foundation-model damage classifiers reach a similar ceiling.** Single-image DINOv3 ViT-L models and frozen DINOv2 heads score around macro-F1 0.62 on hurricane and wildfire typologies (Xiao et al., 2026; Siva & Cross-Zamirski, 2026). This is close to our 0.636.

**The gap we address.** One hurricane, about 1,077 labelled buildings, and leave-one-area-out evaluation. This setting is small-data and within-event but cross-area. It tests whether general-purpose foundation features, rather than an xBD-trained specialist, carry damage information. A further caveat is that the CRASAR-U-DROIDs labels were made on sUAS (drone) orthomosaics (Manzini et al., 2024) but we apply them to 0.3 m satellite imagery. Some damage visible to the annotators may therefore be invisible to our models.

- **Gupta, R., Hosfelt, R., Sajeev, S., Patel, N., Goodman, B., Doshi, J., Heim, E., Choset, H., & Gaston, M. (2019).** *xBD: A dataset for assessing building damage from satellite imagery* (arXiv:1911.09296). arXiv. https://arxiv.org/abs/1911.09296 `[PDF]`
  Introduces xBD and the Joint Damage Scale (four ordinal classes), with pre/post Maxar imagery across many disaster types. It is the basis of the xView2 challenge.
  *Relevance to us:* our 4-class labels follow the same scale, and the HOT zero-shot baseline was trained on xBD.
- **Zheng, Z., Zhong, Y., Wang, J., Ma, A., & Zhang, L. (2021).** Building damage assessment for rapid disaster response with a deep object-based semantic change detection framework: From natural disasters to man-made disasters. *Remote Sensing of Environment, 265*, 112636. https://doi.org/10.1016/j.rse.2021.112636 `[no PDF]`
  ChangeOS: a unified deep object-based semantic change detection network that localises buildings and classifies damage per object, so that a building cannot receive inconsistent pixel labels.
  *Relevance to us:* this is the object-level (per-footprint) formulation we also use, and a strong specialist baseline.
- **Shen, Y., Zhu, S., Yang, T., Chen, C., Pan, D., Chen, J., Xiao, L., & Du, Q. (2022).** BDANet: Multiscale convolutional neural network with cross-directional attention for building damage assessment from satellite images. *IEEE Transactions on Geoscience and Remote Sensing, 60*, 1–14. https://doi.org/10.1109/TGRS.2021.3080580 (arXiv:2105.07364) `[PDF]`
  A two-stage Siamese CNN: building segmentation, then damage classification with cross-directional attention between the pre and post branches. It uses targeted augmentation (CutMix) for the hard classes.
  *Relevance to us:* a canonical Siamese pre/post fusion design, and an example of handling the hard minor and major classes.
- **Benson, V., & Ecker, A. (2020).** *Assessing out-of-domain generalization for robust building damage detection* (arXiv:2011.10328). NeurIPS 2020 Workshop on AI for Humanitarian Assistance and Disaster Response. https://arxiv.org/abs/2011.10328 `[PDF]`
  Shows that leading xView2 models drop substantially on disasters not seen in training, and that in-distribution performance does not predict out-of-distribution performance.
  *Relevance to us:* this justifies leave-one-area-out evaluation and explains why the xBD-trained zero-shot model cannot be assumed to transfer.
- **Manzini, T., Perali, P., Karnik, R., & Murphy, R. (2024).** *CRASAR-U-DROIDs: A large scale benchmark dataset for building alignment and damage assessment in georectified sUAS imagery* (arXiv:2407.17673). arXiv. https://arxiv.org/abs/2407.17673 `[PDF]`
  Contains 52 sUAS orthomosaics from 10 US disasters, including Hurricane Ian: 21,716 building polygons labelled on the Joint Damage Scale by 130 annotators, plus alignment adjustments.
  *Relevance to us:* this is the source of our labels. Its sUAS-versus-satellite mismatch and its alignment annotations matter for label noise.
- **Dietrich, O., Alfredsson, M., Arens, E., Metzger, N., Peters, T., Scheibenreif, L., Wegner, J. D., & Schindler, K. (2025).** *The potential of Copernicus satellites for disaster response: Retrieving building damage from Sentinel-1 and Sentinel-2* (arXiv:2511.05461). arXiv. https://arxiv.org/abs/2511.05461 `[PDF]`
  Introduces xBD-S12 (Sentinel-1/2 pairs aligned to xBD). It finds that more complex architectures struggle to generalise to unseen disasters and that geospatial foundation models bring little practical benefit.
  *Relevance to us:* recent evidence that architectural complexity does not buy cross-event robustness, which supports a simple frozen-feature probe.
- **Xiao, Y., Ho, Y.-H., Thasma, S., Ma, J., & Mostafavi, A. (2026).** *Damage-TriageFormer: A foundation-model framework for typology-based building damage assessment from mono-temporal imagery* (arXiv:2606.12248). arXiv. https://arxiv.org/abs/2606.12248 `[PDF]`
  A DINOv3 ViT-L model conditioned on building footprints, using post-event imagery only, trained on NOAA imagery from Hurricanes Michael and Helene and the 2025 LA fires. It reports macro-F1 of 0.624 on validation and 0.619 on a held-out split.
  *Relevance to us:* the closest recent comparison point. A DINO-family ViT-L reaches about the same macro-F1 as our frozen DINOv2 probe.
- **Siva, S., & Cross-Zamirski, J. (2026).** *Building damage detection using satellite images and patch-based transformer methods* (arXiv:2602.08117). arXiv. https://arxiv.org/abs/2602.08117 `[PDF]`
  Evaluates DINOv2-small and DeiT on xBD multi-class damage with frozen backbones, a trained head and patch-based preprocessing. It emphasises label noise and severe class imbalance.
  *Relevance to us:* a direct precedent for the "frozen DINOv2 + head" approach on damage classes.

## Theme 2. Change detection with foundation models and ViTs

**Synthesis.** Self-supervised ViTs, DINOv2 in particular, produce general-purpose patch features that work well with only a linear probe (Oquab et al., 2023). DINOv3 adds better dense features and a model distilled on satellite imagery (Siméoni et al., 2025). Remote-sensing-specific foundation models use masked autoencoding on multispectral and temporal stacks: SatMAE (Cong et al., 2022) and Prithvi (Jakubik et al., 2023). For change detection, two strategies use frozen backbones. One adds a lightweight bi-temporal adapter to a frozen foundation model (BAN; Li et al., 2024). The other compares frozen features with no training at all (AnyChange, built on SAM; Zheng et al., 2024).

**The gap we address.** Most of this work targets binary or semantic land-cover change on benchmarks such as LEVIR-CD and SECOND. Few studies test frozen generalist features on ordinal, object-level damage grading, or compare them with vision-language models trained on the same features.

- **Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., . . . Bojanowski, P. (2023).** *DINOv2: Learning robust visual features without supervision* (arXiv:2304.07193). arXiv. https://arxiv.org/abs/2304.07193 `[PDF]`
  Self-supervised ViTs (up to ViT-g, distilled to ViT-L/B/S) trained on 142M curated images. Their frozen features match or beat weakly supervised features under linear probing.
  *Relevance to us:* our best model is exactly this setting (frozen ViT-L/14 + linear probe), and the same encoder feeds our LLaVA-style VLM.
- **Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., . . . Bojanowski, P. (2025).** *DINOv3* (arXiv:2508.10104). arXiv. https://arxiv.org/abs/2508.10104 `[PDF]`
  Scales DINO self-supervised training and adds a technique to keep dense features from degrading. It releases model families including a variant trained on satellite imagery.
  *Relevance to us:* the backbone family of the HOT baseline (DINOv3-SAT), and the obvious encoder upgrade to test.
- **Cong, Y., Khanna, S., Meng, C., Liu, P., Rozi, E., He, Y., Burke, M., Lobell, D. B., & Ermon, S. (2022).** *SatMAE: Pre-training transformers for temporal and multi-spectral satellite imagery* (arXiv:2207.08051). NeurIPS 2022. https://arxiv.org/abs/2207.08051 `[PDF]`
  Masked-autoencoder pretraining with temporal and spectral-group encodings for satellite time series.
  *Relevance to us:* the representative remote-sensing-specific foundation model to contrast with generic DINOv2.
- **Jakubik, J., Roy, S., Phillips, C. E., Fraccaro, P., Godwin, D., Zadrozny, B., Szwarcman, D., Gomes, C., Nyirjesy, G., Edwards, B., Kimura, D., Simumba, N., Chu, L., Mukkavilli, S. K., Lambhate, D., Das, K., Bangalore, R., Oliveira, D., Muszynski, M., . . . Ramachandran, R. (2023).** *Foundation models for generalist geospatial artificial intelligence* (arXiv:2310.18660). arXiv. https://arxiv.org/abs/2310.18660 `[PDF]`
  Prithvi (NASA/IBM): a temporal ViT masked autoencoder pretrained on Harmonized Landsat-Sentinel data and fine-tuned for flood, burn-scar and crop mapping.
  *Relevance to us:* the main medium-resolution geospatial foundation model. It does not fit 0.3 m RGB well, which is an argument for DINO-type encoders.
- **Li, K., Cao, X., & Meng, D. (2024).** A new learning paradigm for foundation model-based remote-sensing change detection. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–12. https://doi.org/10.1109/TGRS.2024.3365825 (arXiv:2312.01163) `[PDF]`
  BAN: a frozen foundation model (for example CLIP) feeds a trainable bi-temporal adapter branch through bridging modules.
  *Relevance to us:* a template for "frozen encoder + small trainable bi-temporal head", between our linear probe and full fine-tuning.
- **Zheng, Z., Zhong, Y., Zhang, L., & Ermon, S. (2024).** *Segment any change* (arXiv:2402.01188). NeurIPS 2024. https://arxiv.org/abs/2402.01188 `[PDF]`
  AnyChange: training-free zero-shot change detection that matches SAM latent features across the two dates.
  *Relevance to us:* shows that comparing frozen features across dates is a workable zero-shot change signal. It is a possible zero-shot baseline or co-scientist instrument.

## Theme 3. Vision-language models for remote sensing, change and disasters

**Synthesis.** Remote-sensing VLMs first adapted CLIP (RemoteCLIP; Liu et al., 2024) and LLaVA-style instruction tuning: GeoChat (Kuckreja et al., 2023) and LHRS-Bot (Muhtar et al., 2024). Bi-temporal change captioning began with LEVIR-CC and RSICCformer (Liu et al., 2022). LLaVA-style change assistants followed: ChangeChat (Deng et al., 2024), CDChat (Noman et al., 2024) and TEOChat (Irvin et al., 2024), the last trained on tasks that include xBD damage. Disaster-specific instruction datasets and benchmarks are recent: DisasterM3 (Wang et al., 2025) and DisasterInsight (Tehrani et al., 2026).

The consistent finding is that general VLMs zero-shot are poor at fine-grained damage grading and counting. GPT-4V "systematically fails" on xBD damage categories (Zhang & Wang, 2024). Generic VLMs struggle on disaster tasks until fine-tuned on disaster data (Wang et al., 2025). Instruction tuning helps but does not close the building-centric gap (Tehrani et al., 2026). A 2026 Google study uses Gemma for building damage assessment by text sequence prediction (Dietrich et al., 2026).

**The gap we address.** Nearly all of these systems use a CLIP or SigLIP encoder and large xBD-scale training sets. None tests an encoder-free LLM, or a DINOv2-projector VLM, trained on about 1k buildings from a single event under leave-one-area-out evaluation.

- **Liu, F., Chen, D., Guan, Z., Zhou, X., Zhu, J., Ye, Q., Fu, L., & Zhou, J. (2024).** RemoteCLIP: A vision language foundation model for remote sensing. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–16. https://doi.org/10.1109/TGRS.2024.3390838 (arXiv:2306.11029) `[PDF]`
  Continues CLIP pretraining on remote-sensing image-text pairs, built by converting detection and segmentation annotations into captions.
  *Relevance to us:* the standard remote-sensing contrastive encoder, and an alternative to DINOv2 inside the projector VLM.
- **Kuckreja, K., Danish, M. S., Naseer, M., Das, A., Khan, S., & Khan, F. S. (2023).** *GeoChat: Grounded large vision-language model for remote sensing* (arXiv:2311.15826). arXiv. https://arxiv.org/abs/2311.15826 `[PDF]`
  A LLaVA-1.5-based remote-sensing VLM tuned on a generated remote-sensing instruction set, with region-level and grounded outputs.
  *Relevance to us:* the archetype of a LLaVA-style remote-sensing VLM. It is single-image, so it cannot see change.
- **Muhtar, D., Li, Z., Gu, F., Zhang, X., & Xiao, P. (2024).** LHRS-Bot: Empowering remote sensing with VGI-enhanced large multimodal language model. In *Computer Vision – ECCV 2024* (Lecture Notes in Computer Science, pp. 440–457). Springer. https://doi.org/10.1007/978-3-031-72904-1_26 (arXiv:2402.02544) `[PDF]`
  Uses OpenStreetMap (volunteered geographic information) to build large-scale remote-sensing image-text alignment data, with multi-level vision-language alignment and curriculum training.
  *Relevance to us:* shows that remote-sensing VLMs need large alignment corpora, far beyond our 1k buildings.
- **Liu, C., Zhao, R., Chen, H., Zou, Z., & Shi, Z. (2022).** Remote sensing image change captioning with dual-branch transformers: A new method and a large scale dataset. *IEEE Transactions on Geoscience and Remote Sensing, 60*, 1–20. https://doi.org/10.1109/TGRS.2022.3218921 `[no PDF]`
  Introduces the LEVIR-CC change-captioning dataset and RSICCformer, a dual-branch transformer that describes changes between bi-temporal images.
  *Relevance to us:* the origin of remote-sensing change captioning (RSICC), the language-side counterpart of our change classification.
- **Deng, P., Zhou, W., & Wu, H. (2024).** *ChangeChat: An interactive model for remote sensing change analysis via multimodal instruction tuning* (arXiv:2409.08582). arXiv. https://arxiv.org/abs/2409.08582 `[PDF]`
  A bi-temporal VLM instruction-tuned for interactive change captioning, counting and localisation.
  *Relevance to us:* closest in design to our before|after VLM, but on general urban change rather than damage.
- **Noman, M., Ahsan, N., Naseer, M., Cholakkal, H., Anwer, R. M., Khan, S., & Khan, F. S. (2024).** *CDChat: A large multimodal model for remote sensing change description* (arXiv:2409.16261). arXiv. https://arxiv.org/abs/2409.16261 `[PDF]`
  A LLaVA-style bi-temporal model and an annotated change-description instruction set built from change-detection benchmarks.
  *Relevance to us:* another bi-temporal LLaVA-style precedent, and evidence that general VLMs need change-specific tuning.
- **Irvin, J. A., Liu, E. R., Chen, J. C., Dormoy, I., Kim, J., Khanna, S., Zheng, Z., & Ermon, S. (2024).** *TEOChat: A large vision-language assistant for temporal Earth observation data* (arXiv:2410.06234). ICLR 2025. https://arxiv.org/abs/2410.06234 `[PDF]`
  A temporal Earth-observation VLM trained on an instruction set that includes building change and damage assessment. It matches some specialist models and beats GPT-4o and Gemini 1.5 Pro on several temporal tasks.
  *Relevance to us:* the most direct VLM precedent for damage from image sequences, and a candidate baseline.
- **Wang, J., Xuan, W., Qi, H., Liu, Z., Liu, K., Wu, Y., Chen, H., Song, J., Xia, J., Zheng, Z., & Yokoya, N. (2025).** *DisasterM3: A remote sensing vision-language dataset for disaster damage assessment and response* (arXiv:2505.21089). arXiv. https://arxiv.org/abs/2505.21089 `[PDF]`
  A dataset of 26,988 bi-temporal images and 123k instruction pairs over 36 events (optical and SAR). Fourteen generic and remote-sensing VLMs struggle on its disaster tasks, and fine-tuning gives consistent gains.
  *Relevance to us:* a benchmark showing that zero-shot VLMs are weak at damage, and a possible source of pre-training data before our Ian fine-tune.
- **Zhang, C., & Wang, S. (2024).** *Good at captioning, bad at counting: Benchmarking GPT-4V on Earth observation data* (arXiv:2401.17600). arXiv. https://arxiv.org/abs/2401.17600 `[PDF]`
  The VLEO benchmark. On xBD pre/post pairs GPT-4V "systematically fails" to count and categorise damaged buildings (R² = 0.10 for the destroyed class), despite strong captioning.
  *Relevance to us:* the clearest published evidence that frontier VLMs are poor zero-shot damage graders, consistent with Gemma 4 31B's macro-F1 of 0.32.
- **Tehrani, S., Xu, Y., Haglund, L., Berg, A., Zhambulova, G., & Felsberg, M. (2026).** *DisasterInsight: A building-centric benchmark for evaluating vision-language models in disaster response* (arXiv:2601.18493). TerraBytes Workshop, ECCV 2026. https://arxiv.org/abs/2601.18493 `[PDF]`
  A building-instance benchmark on xBD (134k instructions, 15 tasks). VLMs do better on visible damage cues than on function, counting or grounded reporting, and instruction tuning does not close the gap.
  *Relevance to us:* building-level VLM evaluation that matches our per-footprint framing.
- **Dietrich, O., Sapkota, K., Schindler, K., & Beryozkin, G. (2026).** *GeBDA: Building damage assessment as text-based sequence prediction* (arXiv:2608.28567). arXiv. https://arxiv.org/abs/2608.28567 `[PDF]`
  Treats building damage assessment as autoregressive generation of bounding boxes plus damage labels from bi-temporal images with a Gemma-based VLM. The preliminary results are promising.
  *Relevance to us:* the closest prior work, also Gemma on before/after pairs. Compare its training scale and formulation against our collapse.
- **Liu, C., Chen, K., Zhang, H., Qi, Z., Zou, Z., & Shi, Z. (2024).** Change-Agent: Toward interactive comprehensive remote sensing change interpretation and analysis. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–16. https://doi.org/10.1109/TGRS.2024.3425815 (arXiv:2403.19646) `[PDF]`
  An LLM "brain" calls a multi-level change-interpretation model (change masks plus captions, trained on LEVIR-MCI) as its "eyes" to answer change questions.
  *Relevance to us:* architecturally the same idea as our co-scientist (LLM plus vision instrument), applied to change analysis.

## Theme 4. VLM architecture: projectors, encoders and encoder-free models

**Synthesis.** The dominant recipe connects a frozen vision encoder to an LLM through a learned connector. BLIP-2 uses a Q-Former (Li et al., 2023). LLaVA uses a linear or MLP projector trained in two stages: (1) projector-only feature alignment on image-caption pairs, then (2) instruction tuning of projector and LLM (Liu et al., 2023a, 2023b). Later work shows the encoder choice matters. CLIP-based MLLMs fail on "CLIP-blind" image pairs, and mixing in DINOv2 features helps (Tong et al., 2024a). DINOv2 is competitive on vision-centric tasks but behind language-supervised encoders on overall benchmarks (Tong et al., 2024b). Fusing DINOv2 with SigLIP improves localisation, and the separate stage-1 alignment can often be dropped (Karamcheti et al., 2024).

Encoder-free (monolithic) models feed raw patches to the decoder: Fuyu (Bavishi et al., 2023), EVE (Diao et al., 2024), Mono-InternVL (Luo et al., 2025) and Gemma 4 12B (Gemma Team, 2026). These papers report slow convergence, unstable optimisation and forgetting unless training is large-scale and carefully staged.

**The gap we address.** Encoder-free versus encoder-based VLMs has been compared on natural-image benchmarks with millions of samples. It has not been compared on a small, fine-grained, bi-temporal remote-sensing task, and no one has tested DINOv2 as the encoder for damage reasoning.

- **Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023a).** *Visual instruction tuning* (arXiv:2304.08485). NeurIPS 2023. https://arxiv.org/abs/2304.08485 `[PDF]`
  LLaVA: a frozen CLIP ViT-L/14 encoder, a linear projector into Vicuna, and two-stage training (projector-only alignment on about 595K caption pairs, then end-to-end instruction tuning on GPT-generated data).
  *Relevance to us:* our model (b) follows this recipe with DINOv2 in place of CLIP; our current run is its stage 1.
- **Liu, H., Li, C., Li, Y., & Lee, Y. J. (2023b).** *Improved baselines with visual instruction tuning* (arXiv:2310.03744). CVPR 2024. https://arxiv.org/abs/2310.03744 `[PDF]`
  LLaVA-1.5: a two-layer MLP projector and academic VQA data with short-answer prompts. It argues the fully connected connector is "surprisingly powerful and data-efficient" (1.2M samples in total).
  *Relevance to us:* the source of our MLP projector and of short-answer prompting for classification.
- **Li, J., Li, D., Savarese, S., & Hoi, S. (2023).** *BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models* (arXiv:2301.12597). arXiv. https://arxiv.org/abs/2301.12597 `[PDF]`
  Bridges a frozen image encoder and a frozen LLM with a lightweight Querying Transformer trained in two stages.
  *Relevance to us:* the main alternative connector (a learned query bottleneck), which may suit few-sample settings better than per-patch projection.
- **Tong, S., Liu, Z., Zhai, Y., Ma, Y., LeCun, Y., & Xie, S. (2024a).** *Eyes wide shut? Exploring the visual shortcomings of multimodal LLMs* (arXiv:2401.06209). arXiv. https://arxiv.org/abs/2401.06209 `[PDF]`
  Identifies CLIP-blind image pairs (the MMVP benchmark) on which MLLMs, including GPT-4V, fail. Mixing in DINOv2 self-supervised features (Mixture of Features) improves visual grounding.
  *Relevance to us:* direct evidence that a VLM's visual failures come from its encoder, and that DINOv2 adds fine visual detail.
- **Tong, S., Brown, E., Wu, P., Woo, S., Middepogu, M., Akula, S. C., Yang, J., Yang, S., Iyer, A., Pan, X., Wang, Z., Fergus, R., LeCun, Y., & Xie, S. (2024b).** *Cambrian-1: A fully open, vision-centric exploration of multimodal LLMs* (arXiv:2406.16860). NeurIPS 2024. https://arxiv.org/abs/2406.16860 `[PDF]`
  Compares more than 20 encoders inside MLLMs. Language-supervised encoders lead overall, but "a well-trained self-supervised model like DINOv2 can also achieve competitive performance on vision-centric tasks."
  *Relevance to us:* supports using DINOv2 for a perceptual (non-OCR, non-knowledge) task like damage, and warns that MLLM benchmarks under-rate it.
- **Karamcheti, S., Nair, S., Balakrishna, A., Liang, P., Kollar, T., & Sadigh, D. (2024).** *Prismatic VLMs: Investigating the design space of visually-conditioned language models* (arXiv:2402.07865). ICML 2024. https://arxiv.org/abs/2402.07865 `[PDF]`
  A controlled study of VLM design. Multi-stage training (separate projector alignment) can be dropped without loss, and fused DINOv2 + SigLIP features significantly improve localisation and challenge tasks.
  *Relevance to us:* questions whether our projector-only stage 1 is necessary, and suggests DINOv2+SigLIP fusion as a next step.
- **Bavishi, R., Elsen, E., Hawthorne, C., Nye, M., Odena, A., Somani, A., & Taşırlar, S. (2023, October 17).** *Fuyu-8B: A multimodal architecture for AI agents* [Blog post]. Adept. https://www.adept.ai/blog/fuyu-8b `[no PDF]`
  A decoder-only transformer with no image encoder: image patches are linearly projected straight into the first transformer layer.
  *Relevance to us:* the first widely used encoder-free VLM and the design ancestor of Gemma 4 12B's patch input.
- **Diao, H., Cui, Y., Li, X., Wang, Y., Lu, H., & Wang, X. (2024).** *Unveiling encoder-free vision-language models* (arXiv:2406.11832). NeurIPS 2024. https://arxiv.org/abs/2406.11832 `[PDF]`
  EVE. Reports that "direct training without encoders results in slow convergence and large performance gaps". Fixes this with a staged recipe and extra visual supervision on 35M samples.
  *Relevance to us:* the key citation for the data hunger of encoder-free models, explaining why about 1k pairs cannot teach Gemma 4 12B damage perception.
- **Luo, G., Yang, X., Dou, W., Wang, Z., Liu, J., Dai, J., Qiao, Y., & Zhu, X. (2025).** *Mono-InternVL: Pushing the boundaries of monolithic multimodal large language models with endogenous visual pre-training* (arXiv:2410.08202). CVPR 2025. https://arxiv.org/abs/2410.08202 `[PDF]`
  Finds that pretraining monolithic MLLMs "suffer[s] from unstable optimization or catastrophic forgetting". It freezes the LLM and adds visual experts trained progressively from noisy to high-quality data.
  *Relevance to us:* a second source for instability in encoder-free training, and an argument for freezing the LLM (as our projector-only run does).
- **Gemma Team, Kamath, A., Ferret, J., Pathak, S., Vieillard, N., Merhej, R., Perrin, S., Matejovicova, T., Ramé, A., Rivière, M., Rouillard, L., Mesnard, T., Cideron, G., Grill, J.-B., Ramos, S., Yvinec, E., Casbon, M., Pot, E., Penchev, I., . . . Hussenot, L. (2025).** *Gemma 3 technical report* (arXiv:2503.19786). arXiv. https://arxiv.org/abs/2503.19786 `[PDF]`
  Open multimodal Gemma models (1B–27B) with a SigLIP-based vision encoder, long context and distillation-based training.
  *Relevance to us:* the encoder-based predecessor architecture, and a control if Gemma 4 12B's encoder-free design is suspected.
- **Gemma Team, Abd, S. E., Aggarwal, V., Algayres, R., Andreev, A., Bachem, O., Ballantyne, I., Brick, C., Cărbune, V., Casbon, M., Chaturvedi, M., Chawla, A., Cotruta, V., Coucke, A., Culliton, P., Dadashi, R., Dixon, L., Elhawaty, M., Evci, U., . . . Zou, C. (2026).** *Gemma 4 technical report* (arXiv:2607.02770). arXiv. https://arxiv.org/abs/2607.02770 `[PDF]`
  Models from 2.3B to 31B. Most sizes use frozen 150M or 550M ViT encoders (patch 16, 3×3 pooled). The 12B model is "trained from scratch" encoder-free: it takes 48×48×3 RGB patches through a single 35M-parameter matmul with 2D positional embeddings.
  *Relevance to us:* defines model (a). Note that the report gives the 12B input unit as **48×48 px** patches, not 16 px. At 0.3 m that is about 14 m per token, so check our description and preprocessing.

## Theme 5. Fine-tuning pitfalls: LoRA, label-prior collapse, class imbalance

**Synthesis.** LoRA (Hu et al., 2021) and QLoRA (Dettmers et al., 2023) make fine-tuning billion-parameter models feasible on a single machine. They do not change what the data can identify. On small, imbalanced data, cross-entropy is minimised early by predicting the class prior. Remedies reweight the loss: down-weighting easy majority examples with focal loss (Lin et al., 2017), or weighting classes by their "effective number" of samples (Cui et al., 2019). Two LLM-specific findings matter here. Language models carry an answer-prior bias, including majority-label bias, that calibration can remove (Zhao et al., 2021). Large VLMs often answer "vision" questions without using the image (Chen et al., 2024).

**The gap we address.** These failure modes are documented separately. We observe them together in one bi-temporal remote-sensing VLM (AUC 0.50 with the predictions equal to the prior), and can test which remedy restores image use.

- **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021).** *LoRA: Low-rank adaptation of large language models* (arXiv:2106.09685). arXiv. https://arxiv.org/abs/2106.09685 `[PDF]`
  Freezes pretrained weights and trains low-rank update matrices, cutting trainable parameters by orders of magnitude with comparable quality.
  *Relevance to us:* the adaptation method used in both of our VLM runs.
- **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient finetuning of quantized LLMs* (arXiv:2305.14314). NeurIPS 2023. https://arxiv.org/abs/2305.14314 `[PDF]`
  LoRA on a 4-bit (NF4) quantised frozen model, with double quantisation and paged optimisers.
  *Relevance to us:* the memory-efficient option for 12B and 31B models on the Mac Studio. Quantisation is another possible source of instability to rule out.
- **Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017).** *Focal loss for dense object detection* (arXiv:1708.02002). ICCV 2017. https://arxiv.org/abs/1708.02002 `[PDF]`
  Adds a modulating factor to cross-entropy that down-weights well-classified (mostly majority) examples so that training focuses on hard ones.
  *Relevance to us:* a direct counter to the "predict the prior" minimum. It can be applied to the label-token logits.
- **Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019).** *Class-balanced loss based on effective number of samples* (arXiv:1901.05555). CVPR 2019. https://arxiv.org/abs/1901.05555 `[PDF]`
  Re-weights the loss by the inverse "effective number" of samples per class, (1−βⁿ)/(1−β), for long-tailed data.
  *Relevance to us:* a principled class weighting for our skewed four-class distribution.
- **Zhao, T. Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021).** *Calibrate before use: Improving few-shot performance of language models* (arXiv:2102.09690). ICML 2021. https://arxiv.org/abs/2102.09690 `[PDF]`
  Shows that LM classification is biased toward certain answers (majority label, recency, common tokens). Proposes contextual calibration with a content-free input.
  *Relevance to us:* explains prior-driven answers. A "blank image" calibration is an inexpensive fix for 31B zero-shot over-calling.
- **Chen, L., Li, J., Dong, X., Zhang, P., Zang, Y., Chen, Z., Duan, H., Wang, J., Qiao, Y., Lin, D., & Zhao, F. (2024).** *Are we on the right way for evaluating large vision-language models?* (arXiv:2403.20330). arXiv. https://arxiv.org/abs/2403.20330 `[PDF]`
  Finds that visual content is unnecessary for many benchmark items (for example, GeminiPro scores 42.9% on MMMU with no image). Introduces the vision-indispensable MMStar benchmark.
  *Relevance to us:* motivates a "no-image / shuffled-image" control to show whether our VLM uses the pixels at all.

## Theme 6. LLM agents for scientific discovery and geospatial AI

**Synthesis.** Multi-agent LLM systems now generate, debate and rank hypotheses. Co-Scientist (Gottweis et al., 2026) uses tournament evolution and reports biomedical hypotheses later validated in the lab. The AI Scientist (Lu et al., 2024) automates the whole loop from idea to paper. In GIS, the autonomous-GIS line, LLM-Geo (Li & Ning, 2023) followed by GIS Copilot (Akinboyewa et al., 2025), lets LLMs write and run spatial-analysis code, and Change-Agent (Liu et al., 2024) pairs an LLM with a change model. The independent evaluation of The AI Scientist (Beel et al., 2025) shows the risks: poor novelty judgments, 42% of experiments failing from coding errors, and weakly supported manuscripts. Verification and human oversight therefore remain the bottleneck.

**The gap we address.** Our co-scientist is narrow and human-gated, and uses a measurement instrument (DINO features) plus public data APIs to test failure hypotheses for one model. This is a "discovery, not productivity" use that the general systems do not evaluate.

- **Gottweis, J., Weng, W.-H., Daryin, A., Tu, T., Sirkovic, P., Myaskovsky, A., Glowaty, G., Weissenberger, F., Orlandi, A., Popovici, D., Palepu, A., Rong, K., Tanno, R., Saab, K., Zhang, F., Blum, J., Carroll, A., Kulkarni, K., Tomašev, N., . . . Natarajan, V. (2026).** Accelerating scientific discovery with Co-Scientist. *Nature, 655*(8122), 487–496. https://doi.org/10.1038/s41586-026-10644-y (preprint arXiv:2502.18864, first posted as "Towards an AI co-scientist") `[PDF]`
  A Gemini-based multi-agent system that generates, critiques and ranks hypotheses (tournament evolution, test-time compute scaling), validated in drug repurposing and antimicrobial-resistance studies.
  *Relevance to us:* the named model for our Gemma co-scientist. Its generate–critique–rank loop and wet-lab validation are the standard for our verification step.
- **Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., & Ha, D. (2024).** *The AI Scientist: Towards fully automated open-ended scientific discovery* (arXiv:2408.06292). arXiv. https://arxiv.org/abs/2408.06292 `[PDF]`
  An end-to-end pipeline that generates ideas, writes code, runs experiments, writes papers and reviews them automatically (under $15 per paper).
  *Relevance to us:* the fully autonomous end of the design space that our human-gated agent deliberately avoids.
- **Beel, J., Kan, M.-Y., & Baumgart, M. (2025).** Evaluating Sakana's AI Scientist: Bold claims, mixed results, and a promising future? *ACM SIGIR Forum, 59*(1), 1–20. https://doi.org/10.1145/3769733.3769747 (arXiv:2502.14297) `[PDF]`
  An independent test of The AI Scientist. Novelty checks were poor, 42% of experiments failed on coding errors, and manuscripts were thinly cited and sometimes misleading.
  *Relevance to us:* the main citation for confabulation and verification risk in agentic science.
- **Li, Z., & Ning, H. (2023).** Autonomous GIS: The next-generation AI-powered GIS. *International Journal of Digital Earth, 16*(2), 4668–4686. https://doi.org/10.1080/17538947.2023.2278895 (arXiv:2305.06453) `[PDF]`
  Defines autonomous GIS (self-generating, self-organising, self-verifying, self-executing, self-growing) and demonstrates the GPT-4 prototype LLM-Geo.
  *Relevance to us:* the GIScience framing for our agent. Its "self-verifying" goal is exactly the part we keep human-gated.
- **Akinboyewa, T., Li, Z., Ning, H., & Lessani, M. N. (2025).** GIS Copilot: Towards an autonomous GIS agent for spatial analysis. *International Journal of Digital Earth, 18*(1), Article 2497489. https://doi.org/10.1080/17538947.2025.2497489 (arXiv:2411.03205) `[PDF]`
  A QGIS-embedded LLM agent evaluated on more than 100 spatial-analysis tasks. It succeeds on basic and intermediate tasks, but advanced tasks remain hard to run autonomously.
  *Relevance to us:* a recent GeoAgent-style system with an explicit success-by-complexity evaluation we can mirror.
- Change-Agent (Liu et al., 2024; see Theme 3) also belongs here as an LLM-plus-instrument agent for remote-sensing change.

---

## How our results fit the literature

### 1. The encoder-free Gemma 4 12B collapsed to the label prior (AUC 0.50)

- **Encoder-free models need large-scale visual pretraining.** EVE reports that training without encoders gives "slow convergence and large performance gaps", fixed only with a staged recipe on 35M samples (Diao et al., 2024). Mono-InternVL reports "unstable optimization or catastrophic forgetting" for monolithic models (Luo et al., 2025). In Gemma 4 12B, all visual feature extraction sits in one 35M-parameter linear patch projection plus the LLM's own layers (Gemma Team, 2026). A LoRA fine-tune on about 1k pairs is therefore asked to learn new low-level perception (roof texture, debris, missing structure) that an encoder-based model gets for free.
- **The "predict the prior" minimum is cheap and stable.** On imbalanced data, a constant prediction at the class prior is a strong local minimum of cross-entropy. Focal loss and class-balanced loss exist precisely to push training away from it (Lin et al., 2017; Cui et al., 2019). LLMs also bring their own answer-prior bias (Zhao et al., 2021). AUC 0.50 is the signature of a model that ignores its input.
- **VLMs often do not need the image to score well.** MMStar shows that VLMs often reach above-chance scores from text alone (Chen et al., 2024). Our collapse is the extreme case, where the text prompt carries all the information the model uses.
- **Speculative: patch scale.** The report gives the 12B input unit as 48×48 px (Gemma Team, 2026), about 14 m at 0.3 m GSD, so one token mixes a whole small house with its surroundings. Whether this hurts damage perception is speculative and not tested in any cited paper.
- **Speculative: label domain mismatch.** The labels were judged on sUAS imagery (Manzini et al., 2024), which adds noise the satellite pixels cannot resolve. This lowers the attainable signal for every model, not only the VLM.

### 2. Why frozen DINOv2 + linear probe is the strongest model

- **DINOv2 features are built to be linearly separable when frozen** (Oquab et al., 2023). A probe with roughly 4×1024 parameters fits about 1k samples well, whereas fine-tuning has far more capacity than the data. That the fine-tuned DINOv2 only ties the probe agrees with this.
- **DINOv2 is strong for perceptual detail.** Cambrian-1 finds DINOv2 competitive on vision-centric tasks (Tong et al., 2024b). Eyes Wide Shut shows that self-supervised features recover visual distinctions CLIP misses (Tong et al., 2024a). Damage grading is a vision-centric, fine-detail task.
- **Our score sits at a ceiling seen elsewhere.** A DINOv3 ViT-L damage model reports macro-F1 of 0.62 on hurricane and wildfire typologies (Xiao et al., 2026). Frozen DINOv2 heads on xBD face the same imbalance and noise limits (Siva & Cross-Zamirski, 2026). Our 0.636 is in line with these.
- **Specialists do not transfer automatically.** Specialist models degrade on unseen events (Benson & Ecker, 2020; Dietrich et al., 2025). This explains why the xBD-trained HOT model zero-shot is only comparable on binary damage and does not dominate.

### 3. Why the LLaVA-style DINOv2 → MLP → Gemma model diverged with LoRA, and what projector-only training can achieve

- **LLaVA's two stages assume much more data.** Stage 1 aligned the projector on about 595K caption pairs before any LLM tuning (Liu et al., 2023a). LLaVA-1.5's "data-efficient" connector still used 1.2M samples (Liu et al., 2023b). Training projector and LoRA together on about 1k examples skips that alignment, so instability is plausible.
- **Mono-InternVL's fix supports our projector-only run.** Freezing the LLM was its remedy for unstable optimisation (Luo et al., 2025).
- **Stage 1 may not be necessary.** Prismatic reports that separate stage-1 alignment can be dropped without loss at scale (Karamcheti et al., 2024). With our small data, a carefully regularised single stage, or a Q-Former bottleneck (Li et al., 2023), is a fair comparison.
- **Speculative: expected ceiling.** With the LLM frozen and only an MLP trained, the model is roughly "DINOv2 features + nonlinear probe read out through an LLM". It probably cannot beat the linear probe by much on 4-class F1. Its value would be language output, explanations and integration with the agent, not accuracy. Confirm with a no-image control (Chen et al., 2024) and AUC on the label-token logits.

### 4. Why zero-shot Gemma 4 31B scores macro-F1 0.32 and over-calls damage

- **Our result matches published zero-shot evaluations.** GPT-4V "systematically fails" to categorise damaged buildings on xBD (Zhang & Wang, 2024). Fourteen VLMs struggle on DisasterM3 until fine-tuned on disaster data (Wang et al., 2025). Building-level damage reasoning remains weak even after instruction tuning (Tehrani et al., 2026). Gemma 4 31B's 0.32 fits this pattern.
- **Over-calling is consistent with answer-prior bias.** LMs lean toward particular answers independent of content (Zhao et al., 2021).
- **Speculative: the prompt frame.** Telling the model the image is "after Hurricane Ian" may shift its prior toward "damaged". Contextual calibration with a content-free (blank or pre-only) image, following Zhao et al. (2021), would test this directly.
- **Speculative: the encoder.** Gemma 4 31B uses a SigLIP-type contrastive ViT (Gemma Team, 2026). CLIP-family encoders miss fine visual distinctions (Tong et al., 2024a), which may make it hard to see small roof damage and push the LLM back onto its prior.

### 5. The co-scientist

- **Generate–critique–rank is promising, but verification is the bottleneck.** The loop is promising for hypothesis generation (Gottweis et al., 2026). Independent evaluation of an autonomous scientist found frequent failed experiments and over-claimed results (Beel et al., 2025). Our design keeps a human gate and uses DINO as a measurement instrument, like Change-Agent's "eyes" model (Liu et al., 2024) and the self-verifying goal of autonomous GIS (Li & Ning, 2023). This matches the recommended mitigation.
- **Speculative: whether the agent finds true causes.** Whether the agent finds real causes of failure, rather than plausible ones, needs a held-out check: pre-register hypotheses, then test them on the sealed test split.

---

## References (APA 7, alphabetical)

Akinboyewa, T., Li, Z., Ning, H., & Lessani, M. N. (2025). GIS Copilot: Towards an autonomous GIS agent for spatial analysis. *International Journal of Digital Earth, 18*(1), Article 2497489. https://doi.org/10.1080/17538947.2025.2497489

Bavishi, R., Elsen, E., Hawthorne, C., Nye, M., Odena, A., Somani, A., & Taşırlar, S. (2023, October 17). *Fuyu-8B: A multimodal architecture for AI agents* [Blog post]. Adept. https://www.adept.ai/blog/fuyu-8b

Beel, J., Kan, M.-Y., & Baumgart, M. (2025). Evaluating Sakana's AI Scientist: Bold claims, mixed results, and a promising future? *ACM SIGIR Forum, 59*(1), 1–20. https://doi.org/10.1145/3769733.3769747

Benson, V., & Ecker, A. (2020). *Assessing out-of-domain generalization for robust building damage detection* (arXiv:2011.10328). arXiv. https://arxiv.org/abs/2011.10328

Chen, L., Li, J., Dong, X., Zhang, P., Zang, Y., Chen, Z., Duan, H., Wang, J., Qiao, Y., Lin, D., & Zhao, F. (2024). *Are we on the right way for evaluating large vision-language models?* (arXiv:2403.20330). arXiv. https://arxiv.org/abs/2403.20330

Cong, Y., Khanna, S., Meng, C., Liu, P., Rozi, E., He, Y., Burke, M., Lobell, D. B., & Ermon, S. (2022). *SatMAE: Pre-training transformers for temporal and multi-spectral satellite imagery* (arXiv:2207.08051). arXiv. https://arxiv.org/abs/2207.08051

Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). *Class-balanced loss based on effective number of samples* (arXiv:1901.05555). arXiv. https://arxiv.org/abs/1901.05555

Deng, P., Zhou, W., & Wu, H. (2024). *ChangeChat: An interactive model for remote sensing change analysis via multimodal instruction tuning* (arXiv:2409.08582). arXiv. https://arxiv.org/abs/2409.08582

Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient finetuning of quantized LLMs* (arXiv:2305.14314). arXiv. https://arxiv.org/abs/2305.14314

Diao, H., Cui, Y., Li, X., Wang, Y., Lu, H., & Wang, X. (2024). *Unveiling encoder-free vision-language models* (arXiv:2406.11832). arXiv. https://arxiv.org/abs/2406.11832

Dietrich, O., Alfredsson, M., Arens, E., Metzger, N., Peters, T., Scheibenreif, L., Wegner, J. D., & Schindler, K. (2025). *The potential of Copernicus satellites for disaster response: Retrieving building damage from Sentinel-1 and Sentinel-2* (arXiv:2511.05461). arXiv. https://arxiv.org/abs/2511.05461

Dietrich, O., Sapkota, K., Schindler, K., & Beryozkin, G. (2026). *GeBDA: Building damage assessment as text-based sequence prediction* (arXiv:2608.28567). arXiv. https://arxiv.org/abs/2608.28567

Gemma Team, Abd, S. E., Aggarwal, V., Algayres, R., Andreev, A., Bachem, O., Ballantyne, I., Brick, C., Cărbune, V., Casbon, M., Chaturvedi, M., Chawla, A., Cotruta, V., Coucke, A., Culliton, P., Dadashi, R., Dixon, L., Elhawaty, M., Evci, U., . . . Zou, C. (2026). *Gemma 4 technical report* (arXiv:2607.02770). arXiv. https://arxiv.org/abs/2607.02770

Gemma Team, Kamath, A., Ferret, J., Pathak, S., Vieillard, N., Merhej, R., Perrin, S., Matejovicova, T., Ramé, A., Rivière, M., Rouillard, L., Mesnard, T., Cideron, G., Grill, J.-B., Ramos, S., Yvinec, E., Casbon, M., Pot, E., Penchev, I., . . . Hussenot, L. (2025). *Gemma 3 technical report* (arXiv:2503.19786). arXiv. https://arxiv.org/abs/2503.19786

Gottweis, J., Weng, W.-H., Daryin, A., Tu, T., Sirkovic, P., Myaskovsky, A., Glowaty, G., Weissenberger, F., Orlandi, A., Popovici, D., Palepu, A., Rong, K., Tanno, R., Saab, K., Zhang, F., Blum, J., Carroll, A., Kulkarni, K., Tomašev, N., . . . Natarajan, V. (2026). Accelerating scientific discovery with Co-Scientist. *Nature, 655*(8122), 487–496. https://doi.org/10.1038/s41586-026-10644-y

Gupta, R., Hosfelt, R., Sajeev, S., Patel, N., Goodman, B., Doshi, J., Heim, E., Choset, H., & Gaston, M. (2019). *xBD: A dataset for assessing building damage from satellite imagery* (arXiv:1911.09296). arXiv. https://arxiv.org/abs/1911.09296

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-rank adaptation of large language models* (arXiv:2106.09685). arXiv. https://arxiv.org/abs/2106.09685

Irvin, J. A., Liu, E. R., Chen, J. C., Dormoy, I., Kim, J., Khanna, S., Zheng, Z., & Ermon, S. (2024). *TEOChat: A large vision-language assistant for temporal Earth observation data* (arXiv:2410.06234). arXiv. https://arxiv.org/abs/2410.06234

Jakubik, J., Roy, S., Phillips, C. E., Fraccaro, P., Godwin, D., Zadrozny, B., Szwarcman, D., Gomes, C., Nyirjesy, G., Edwards, B., Kimura, D., Simumba, N., Chu, L., Mukkavilli, S. K., Lambhate, D., Das, K., Bangalore, R., Oliveira, D., Muszynski, M., . . . Ramachandran, R. (2023). *Foundation models for generalist geospatial artificial intelligence* (arXiv:2310.18660). arXiv. https://arxiv.org/abs/2310.18660

Karamcheti, S., Nair, S., Balakrishna, A., Liang, P., Kollar, T., & Sadigh, D. (2024). *Prismatic VLMs: Investigating the design space of visually-conditioned language models* (arXiv:2402.07865). arXiv. https://arxiv.org/abs/2402.07865

Kuckreja, K., Danish, M. S., Naseer, M., Das, A., Khan, S., & Khan, F. S. (2023). *GeoChat: Grounded large vision-language model for remote sensing* (arXiv:2311.15826). arXiv. https://arxiv.org/abs/2311.15826

Li, J., Li, D., Savarese, S., & Hoi, S. (2023). *BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models* (arXiv:2301.12597). arXiv. https://arxiv.org/abs/2301.12597

Li, K., Cao, X., & Meng, D. (2024). A new learning paradigm for foundation model-based remote-sensing change detection. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–12. https://doi.org/10.1109/TGRS.2024.3365825

Li, Z., & Ning, H. (2023). Autonomous GIS: The next-generation AI-powered GIS. *International Journal of Digital Earth, 16*(2), 4668–4686. https://doi.org/10.1080/17538947.2023.2278895

Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal loss for dense object detection* (arXiv:1708.02002). arXiv. https://arxiv.org/abs/1708.02002

Liu, C., Chen, K., Zhang, H., Qi, Z., Zou, Z., & Shi, Z. (2024). Change-Agent: Toward interactive comprehensive remote sensing change interpretation and analysis. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–16. https://doi.org/10.1109/TGRS.2024.3425815

Liu, C., Zhao, R., Chen, H., Zou, Z., & Shi, Z. (2022). Remote sensing image change captioning with dual-branch transformers: A new method and a large scale dataset. *IEEE Transactions on Geoscience and Remote Sensing, 60*, 1–20. https://doi.org/10.1109/TGRS.2022.3218921

Liu, F., Chen, D., Guan, Z., Zhou, X., Zhu, J., Ye, Q., Fu, L., & Zhou, J. (2024). RemoteCLIP: A vision language foundation model for remote sensing. *IEEE Transactions on Geoscience and Remote Sensing, 62*, 1–16. https://doi.org/10.1109/TGRS.2024.3390838

Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023a). *Visual instruction tuning* (arXiv:2304.08485). arXiv. https://arxiv.org/abs/2304.08485

Liu, H., Li, C., Li, Y., & Lee, Y. J. (2023b). *Improved baselines with visual instruction tuning* (arXiv:2310.03744). arXiv. https://arxiv.org/abs/2310.03744

Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., & Ha, D. (2024). *The AI Scientist: Towards fully automated open-ended scientific discovery* (arXiv:2408.06292). arXiv. https://arxiv.org/abs/2408.06292

Luo, G., Yang, X., Dou, W., Wang, Z., Liu, J., Dai, J., Qiao, Y., & Zhu, X. (2025). *Mono-InternVL: Pushing the boundaries of monolithic multimodal large language models with endogenous visual pre-training* (arXiv:2410.08202). arXiv. https://arxiv.org/abs/2410.08202

Manzini, T., Perali, P., Karnik, R., & Murphy, R. (2024). *CRASAR-U-DROIDs: A large scale benchmark dataset for building alignment and damage assessment in georectified sUAS imagery* (arXiv:2407.17673). arXiv. https://arxiv.org/abs/2407.17673

Muhtar, D., Li, Z., Gu, F., Zhang, X., & Xiao, P. (2024). LHRS-Bot: Empowering remote sensing with VGI-enhanced large multimodal language model. In *Computer Vision – ECCV 2024* (Lecture Notes in Computer Science, pp. 440–457). Springer. https://doi.org/10.1007/978-3-031-72904-1_26

Noman, M., Ahsan, N., Naseer, M., Cholakkal, H., Anwer, R. M., Khan, S., & Khan, F. S. (2024). *CDChat: A large multimodal model for remote sensing change description* (arXiv:2409.16261). arXiv. https://arxiv.org/abs/2409.16261

Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., Fernandez, P., Haziza, D., Massa, F., El-Nouby, A., Assran, M., Ballas, N., Galuba, W., Howes, R., Huang, P.-Y., Li, S.-W., Misra, I., Rabbat, M., Sharma, V., . . . Bojanowski, P. (2023). *DINOv2: Learning robust visual features without supervision* (arXiv:2304.07193). arXiv. https://arxiv.org/abs/2304.07193

Shen, Y., Zhu, S., Yang, T., Chen, C., Pan, D., Chen, J., Xiao, L., & Du, Q. (2022). BDANet: Multiscale convolutional neural network with cross-directional attention for building damage assessment from satellite images. *IEEE Transactions on Geoscience and Remote Sensing, 60*, 1–14. https://doi.org/10.1109/TGRS.2021.3080580

Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., . . . Bojanowski, P. (2025). *DINOv3* (arXiv:2508.10104). arXiv. https://arxiv.org/abs/2508.10104

Siva, S., & Cross-Zamirski, J. (2026). *Building damage detection using satellite images and patch-based transformer methods* (arXiv:2602.08117). arXiv. https://arxiv.org/abs/2602.08117

Tehrani, S., Xu, Y., Haglund, L., Berg, A., Zhambulova, G., & Felsberg, M. (2026). *DisasterInsight: A building-centric benchmark for evaluating vision-language models in disaster response* (arXiv:2601.18493). arXiv. https://arxiv.org/abs/2601.18493

Tong, S., Liu, Z., Zhai, Y., Ma, Y., LeCun, Y., & Xie, S. (2024a). *Eyes wide shut? Exploring the visual shortcomings of multimodal LLMs* (arXiv:2401.06209). arXiv. https://arxiv.org/abs/2401.06209

Tong, S., Brown, E., Wu, P., Woo, S., Middepogu, M., Akula, S. C., Yang, J., Yang, S., Iyer, A., Pan, X., Wang, Z., Fergus, R., LeCun, Y., & Xie, S. (2024b). *Cambrian-1: A fully open, vision-centric exploration of multimodal LLMs* (arXiv:2406.16860). arXiv. https://arxiv.org/abs/2406.16860

Wang, J., Xuan, W., Qi, H., Liu, Z., Liu, K., Wu, Y., Chen, H., Song, J., Xia, J., Zheng, Z., & Yokoya, N. (2025). *DisasterM3: A remote sensing vision-language dataset for disaster damage assessment and response* (arXiv:2505.21089). arXiv. https://arxiv.org/abs/2505.21089

Xiao, Y., Ho, Y.-H., Thasma, S., Ma, J., & Mostafavi, A. (2026). *Damage-TriageFormer: A foundation-model framework for typology-based building damage assessment from mono-temporal imagery* (arXiv:2606.12248). arXiv. https://arxiv.org/abs/2606.12248

Zhang, C., & Wang, S. (2024). *Good at captioning, bad at counting: Benchmarking GPT-4V on Earth observation data* (arXiv:2401.17600). arXiv. https://arxiv.org/abs/2401.17600

Zhao, T. Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). *Calibrate before use: Improving few-shot performance of language models* (arXiv:2102.09690). arXiv. https://arxiv.org/abs/2102.09690

Zheng, Z., Zhong, Y., Wang, J., Ma, A., & Zhang, L. (2021). Building damage assessment for rapid disaster response with a deep object-based semantic change detection framework: From natural disasters to man-made disasters. *Remote Sensing of Environment, 265*, 112636. https://doi.org/10.1016/j.rse.2021.112636

Zheng, Z., Zhong, Y., Zhang, L., & Ermon, S. (2024). *Segment any change* (arXiv:2402.01188). arXiv. https://arxiv.org/abs/2402.01188

---

*Verified references: 48 (45 with PDFs in `literature/`). Unverified or not cited: the HOT DINOv3-SAT + UperNet damage model (no paper found; cite as software).*
