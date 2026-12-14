### 7.8 Stress test: a task where LoRA fails (knowledge injection)

§7.7 collected the places where LoRA under-performs in the main experiments. To show a **clear, controlled failure case**, we designed a task that targets LoRA's known weakness: learning a large amount of genuinely *new* information (Biderman et al., 2024).

**Task.** The model must memorise N random facts of the form *"What is the secret passcode of agent Gurilo Shilefa?" → "8113"*.

* Agent names are random syllable strings and passcodes are random 4-digit numbers, so nothing can be reused from pre-training.
* Every fact must be **stored in the trainable parameters**.
* Recall is the exact-match accuracy on the same N facts, so this is a pure capacity test, not generalization.
* Every method trains for the same 100 epochs (batch 32, its usual learning rate). In a calibration run, even full fine-tuning recalled only 2.6% of 500 facts after 20 epochs, so a long budget is needed.

{{T:Knowledge-injection stress test}}

![Figure 11. Knowledge-injection stress test: exact-match recall of N random facts after 100 epochs.](../figures/stress_knowledge_injection.png)

{{SECTION:stress_findings}}
