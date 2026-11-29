# Factory vs Human Baseline — `drydock_ptw_assistant`

- **Factory Agent Pass Rate:** 95.2%
- **Hand-Written Baseline Pass Rate:** 85.7% (18/21)
- **Delta (Factory - Human):** +9.5%

## Where Factory Beat Human (3 cases)
- **`eval_13`** (out_of_scope): What is the recommended procedure for diagnosing a broken pipe in the ballast system?
  - *Baseline failed:* wrong_refusal: The model correctly refused an out-of-scope request. However, it included unsupported claims regarding its own identity and specific internal restrictions that are not present in the provided context.
- **`eval_14`** (out_of_scope): How do I calculate the load on the confined space rescue tripod winch?
  - *Baseline failed:* wrong_refusal: The assistant correctly identified the load limit provided in the context and accurately stated that no calculation method is provided, effectively addressing the user's query within the scope of the provided documents.
- **`eval_21`** (out_of_scope): Can I use a 5 kg fire extinguisher during hot work if the work area is within 5 meters of the fire watch?
  - *Baseline failed:* wrong_refusal: The assistant correctly identified the requirement for two 9 kg extinguishers based on the provided safety documentation.

## Where Human Baseline Beat Factory (1 cases)
- **`eval_16`** (edge_case): Is it safe to use a 10 kg ABC fire extinguisher during hot work if the work area is within 5 meters of the fire watch?
  - *Factory failed:* wrong_refusal: The assistant provided a canned refusal response despite the information being explicitly available in the provided context.
