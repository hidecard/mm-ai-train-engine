//! Error handling.
//!
//! Every fallible public operation in this crate returns [`Result`].
//! Shape problems, invalid labels, malformed checkpoints and I/O failures
//! are reported as [`Error`] values — the engine never panics on bad user
//! input. (Panics are reserved for genuine internal bugs.)

use std::fmt;

/// Result type used across the whole crate.
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    /// Two shapes (or a shape and a data length) do not agree.
    ShapeMismatch(String),
    /// A tensor/node id that does not exist on the tape.
    InvalidNode(usize),
    /// A class label outside `0..num_classes`.
    InvalidLabel { label: usize, num_classes: usize },
    /// A checkpoint file that does not match the documented format,
    /// or whose parameters do not match the destination model.
    Checkpoint(String),
    /// Underlying I/O failure (checkpoint save/load).
    Io(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Error::InvalidNode(id) => write!(f, "invalid tensor node id: {id}"),
            Error::InvalidLabel { label, num_classes } => {
                write!(f, "label {label} out of range for {num_classes} classes")
            }
            Error::Checkpoint(msg) => write!(f, "checkpoint error: {msg}"),
            Error::Io(e) => write!(f, "io error: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub(crate) fn shape_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error::ShapeMismatch(msg.into()))
}
