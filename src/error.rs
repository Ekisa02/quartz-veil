use thiserror::Error;

#[derive(Error, Debug)]
pub enum ServiceError {
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl ServiceError {
    pub fn bad_request<T: Into<String>>(msg: T) -> Self { ServiceError::BadRequest(msg.into()) }
}
