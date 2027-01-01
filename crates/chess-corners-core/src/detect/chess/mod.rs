//! The ChESS detector of Bennett & Lasenby, *ChESS: A Fast and Accurate
//! Chessboard Corner Detector* (CVIU 2014): the dense [`response`] over the
//! sampling [`ring`], and the peaks of that map ([`detect`]).

pub mod detect;
pub mod response;
pub mod ring;
