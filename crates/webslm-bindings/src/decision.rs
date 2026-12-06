//! Typed-decision request parsing shared by the two bindings.
use webslm_models::decision::{DecisionOptions, DecisionRequest};

use crate::BindingError;

pub fn parse(
    request: &str,
    options: &str,
) -> Result<(DecisionRequest, DecisionOptions), BindingError> {
    let request: DecisionRequest = serde_json::from_str(request)
        .map_err(|e| BindingError::invalid_argument(format!("invalid decision request: {e}")))?;
    request.validate()?;
    let options = serde_json::from_str(options)
        .map_err(|e| BindingError::invalid_argument(format!("invalid decision options: {e}")))?;
    Ok((request, options))
}
