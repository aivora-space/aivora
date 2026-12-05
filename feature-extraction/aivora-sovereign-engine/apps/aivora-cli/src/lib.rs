//! Aivora CLI — native source-code similarity analysis.
//!
//! This crate provides the testable application components of
//! the Aivora command-line interface.
//!
//! Aivora exposes locally executed machine-learning inference
//! through a compact developer-oriented application built on
//! the canonical Aivora Engine.
//!
//! # Architecture
//!
//! ```text
//! Operating-system arguments
//!             |
//!             v
//!     Command-line configuration
//!             |
//!             v
//!     Application command
//!             |
//!             +--------------------+
//!             |                    |
//!             v                    v
//!     Source-file input     Model configuration
//!             |                    |
//!             +---------+----------+
//!                       |
//!                       v
//!                Aivora Engine
//!                       |
//!                       v
//!               Native prediction
//!                       |
//!                       v
//!              Output presentation
//! ```
//!
//! # Responsibilities
//!
//! The command-line application is designed to provide:
//!
//! - Strict command-line argument parsing.
//! - Explicit experimental candidate availability.
//! - Verified model and vocabulary initialization.
//! - Bounded local source-file ingestion.
//! - Native pairwise source-code similarity prediction.
//! - Human-readable terminal presentation.
//! - Structured JSON output.
//! - Stable process-level diagnostic identifiers.
//! - Application-level deployment configuration.
//!
//! # Native Execution
//!
//! Mathematical inference and representation extraction are
//! delegated to the canonical Aivora Engine.
//!
//! The CLI does not independently implement model algorithms,
//! alter learned parameters, recalculate similarity scores,
//! or override classification thresholds.
//!
//! # Experimental Configurations
//!
//! | Experiment | Representation | Model |
//! |------------|----------------|-------|
//! | E01 | Lexical | Logistic regression |
//! | E02 | Lexical | Gradient boosting |
//! | E03 | Lexical | Multilayer perceptron |
//! | E04 | Structural | Logistic regression |
//! | E05 | Structural | Gradient boosting |
//! | E06 | Structural | Multilayer perceptron |
//! | E07 | Hybrid | Logistic regression |
//! | E08 | Hybrid | Gradient boosting |
//! | E09 | Hybrid | Multilayer perceptron |
//! | E10 | Sequence | Siamese convolutional network |
//!
//! # Feature Configuration
//!
//! Each experimental candidate is enabled through its
//! corresponding Cargo feature, from `e01` through `e10`.
//!
//! The default configuration enables all candidates for
//! development and integration.
//!
//! Independent release distributions should disable default
//! features and explicitly enable their designated candidate.
//!
//! At least one candidate must be enabled.
//!
//! CLI-level candidate availability is intentionally narrower
//! than the additive representation capabilities of the
//! underlying engine.
//!
//! # Deployment
//!
//! Explicit model configuration supports experimental and
//! developer-oriented workflows.
//!
//! A production distribution may provide an independently
//! approved bundled model configuration.
//!
//! Production model selection belongs to the scientific
//! evaluation process and is not performed by this application.
//!
//! # Security and Privacy
//!
//! Submitted source fragments are treated strictly as data.
//!
//! The application is designed for local execution without
//! transmitting source code to external inference services.
//!
//! Trusted model integrity metadata must originate from an
//! independently trusted experimental or release manifest.
//!
//! An artifact digest alone does not establish publisher
//! authenticity.
//!
//! The application is not an operating-system sandbox.
//!
//! # Interpretation
//!
//! Similarity predictions describe the output of a learned
//! source-code comparison model.
//!
//! They do not independently establish plagiarism, authorship,
//! intent, or academic misconduct.
//!
//! # Example: Application Identity
//!
//! ```
//! use aivora_cli::{PROGRAM_NAME, PROGRAM_VERSION};
//!
//! assert_eq!(PROGRAM_NAME, "aivora");
//! assert!(!PROGRAM_VERSION.is_empty());
//! ```
//!
//! # Example: Candidate Availability
//!
//! ``` rust, ignore
//!
//! use aivora_cli::{
//!     ExperimentId,
//!     experiment_enabled,
//!     experiment_name,
//! };
//!
//! assert_eq!(experiment_name(ExperimentId::E01), "E01");
//!
//! assert_eq!(
//!     experiment_enabled(ExperimentId::E01),
//!     cfg!(feature = "e01"),
//! );
//! ```
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

// ================================================================
// Experimental Build Requirements
// ================================================================

#[cfg(not(any(
    feature = "e01",
    feature = "e02",
    feature = "e03",
    feature = "e04",
    feature = "e05",
    feature = "e06",
    feature = "e07",
    feature = "e08",
    feature = "e09",
    feature = "e10",
)))]
compile_error!("aivora-cli requires at least one experimental feature");

// ================================================================
// Public Application Modules
// ================================================================

/// Strict operating-system argument parsing.
pub mod args;

/// Application command execution and native orchestration.
pub mod commands;

/// Explicit and bundled deployment configuration.
pub mod config;

/// Unified application errors and diagnostic identities.
pub mod error;

/// Bounded source-file ingestion and input ownership.
pub mod input;

/// Human-readable and machine-readable output presentation.
pub mod output;

// ================================================================
// Canonical Engine Metadata
// ================================================================

pub use aivora_engine::{
    ArtifactDigest, ExperimentId, ModelFamily, RepresentationKind,
};

// ================================================================
// Application Identity
// ================================================================

/// Canonical public executable name.
pub const PROGRAM_NAME: &str = "aivora";

/// Human-readable application identity.
pub const APPLICATION_NAME: &str = "Aivora";

/// Package version recorded by Cargo at compilation time.
pub const PROGRAM_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version of the structured CLI output schema.
///
/// This schema is independent of the scientific benchmark
/// transport protocol.
pub const OUTPUT_SCHEMA_VERSION: u64 = 1;

// ================================================================
// Process Exit Status
// ================================================================

/// Successful process completion.
///
/// Both positive and negative predictions are successful
/// executions and return this status.
pub const EXIT_SUCCESS: u8 = 0;

/// Operational application failure.
///
/// This includes unsuccessful artifact initialization,
/// source ingestion, prediction, and output operations.
pub const EXIT_FAILURE: u8 = 1;

/// Invalid command-line invocation.
pub const EXIT_USAGE: u8 = 2;

// ================================================================
// Experimental Wire Identity
// ================================================================

/// Returns the canonical textual experiment identifier.
///
/// Experimental identifiers are preserved independently of
/// user-facing model names.
///
/// # Example
///
/// ```
/// use aivora_cli::{ExperimentId, experiment_name};
///
/// assert_eq!(experiment_name(ExperimentId::E10), "E10");
/// ```
#[must_use]
pub const fn experiment_name(experiment: ExperimentId) -> &'static str {
    match experiment {
        ExperimentId::E01 => "E01",
        ExperimentId::E02 => "E02",
        ExperimentId::E03 => "E03",
        ExperimentId::E04 => "E04",
        ExperimentId::E05 => "E05",
        ExperimentId::E06 => "E06",
        ExperimentId::E07 => "E07",
        ExperimentId::E08 => "E08",
        ExperimentId::E09 => "E09",
        ExperimentId::E10 => "E10",
    }
}

// ================================================================
// Experimental Candidate Availability
// ================================================================

/// Returns whether a candidate is explicitly enabled.
///
/// This operation reflects the CLI's own Cargo features rather
/// than the effective representation and model-family features
/// of the underlying engine.
///
/// A hybrid configuration may include additional lower-level
/// representation capabilities without making those candidate
/// identities available through the public CLI.
#[must_use]
pub const fn experiment_enabled(experiment: ExperimentId) -> bool {
    match experiment {
        ExperimentId::E01 => cfg!(feature = "e01"),
        ExperimentId::E02 => cfg!(feature = "e02"),
        ExperimentId::E03 => cfg!(feature = "e03"),
        ExperimentId::E04 => cfg!(feature = "e04"),
        ExperimentId::E05 => cfg!(feature = "e05"),
        ExperimentId::E06 => cfg!(feature = "e06"),
        ExperimentId::E07 => cfg!(feature = "e07"),
        ExperimentId::E08 => cfg!(feature = "e08"),
        ExperimentId::E09 => cfg!(feature = "e09"),
        ExperimentId::E10 => cfg!(feature = "e10"),
    }
}

/// Iterates over explicitly enabled experimental candidates.
///
/// Candidate ordering follows the canonical experiment order.
///
/// The iterator does not allocate a collection.
///
/// # Example
///
/// ```
/// use aivora_cli::{
///     enabled_experiments,
///     experiment_enabled,
/// };
///
/// for experiment in enabled_experiments() {
///     assert!(experiment_enabled(experiment));
/// }
/// ```
pub fn enabled_experiments() -> impl DoubleEndedIterator<Item = ExperimentId> {
    ExperimentId::ALL
        .into_iter()
        .filter(|&experiment| experiment_enabled(experiment))
}

/// Returns the number of explicitly enabled candidates.
///
/// This value describes application-level availability rather
/// than the number of mathematical implementations included
/// in the resulting executable.
#[must_use]
pub fn enabled_experiment_count() -> usize {
    enabled_experiments().count()
}

// ================================================================
// Application Error Contract
// ================================================================

pub use error::{CliError, CliResult};

// ================================================================
// Native Deployment Configuration
// ================================================================

pub use config::{
    BUNDLED_DEPLOYMENT, BundledDeployment, DeploymentConfig, DeploymentOrigin,
    MODEL_DIRECTORY, ModelOptions, VOCABULARY_FILENAME,
};

// ================================================================
// Command-Line Configuration
// ================================================================

pub use args::{
    ColorChoice, Command, CompareOptions, InspectOptions, OutputFormat,
    OutputOptions, parse_args,
};

// ================================================================
// Local Source Ingestion
// ================================================================

pub use input::{SourceFiles, read_source};

// ================================================================
// Application Output
// ================================================================

pub use output::{ModelInfo, write_comparison, write_inspection, write_models};

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // Application Identity
    // ============================================================

    #[test]
    fn executable_name_is_canonical() {
        assert_eq!(PROGRAM_NAME, "aivora");
    }

    #[test]
    fn application_name_is_canonical() {
        assert_eq!(APPLICATION_NAME, "Aivora");
    }

    #[test]
    fn package_version_is_not_empty() {
        assert!(!PROGRAM_VERSION.is_empty());
    }

    #[test]
    fn package_version_matches_cargo_metadata() {
        assert_eq!(PROGRAM_VERSION, env!("CARGO_PKG_VERSION"),);
    }

    #[test]
    fn output_schema_version_is_stable() {
        assert_eq!(OUTPUT_SCHEMA_VERSION, 1);
    }

    // ============================================================
    // Process Status
    // ============================================================

    #[test]
    fn exit_codes_are_stable() {
        assert_eq!(EXIT_SUCCESS, 0);
        assert_eq!(EXIT_FAILURE, 1);
        assert_eq!(EXIT_USAGE, 2);
    }

    #[test]
    fn exit_codes_are_distinct() {
        let codes = [EXIT_SUCCESS, EXIT_FAILURE, EXIT_USAGE];

        let unique: std::collections::BTreeSet<_> = codes.into_iter().collect();

        assert_eq!(unique.len(), codes.len());
    }

    // ============================================================
    // Experimental Identity
    // ============================================================

    #[test]
    fn canonical_experiment_names_are_preserved() {
        let expected = [
            "E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09",
            "E10",
        ];

        let actual = ExperimentId::ALL.map(experiment_name);

        assert_eq!(actual, expected);
    }

    #[test]
    fn experiment_names_are_unique() {
        let names: std::collections::BTreeSet<_> =
            ExperimentId::ALL.into_iter().map(experiment_name).collect();

        assert_eq!(names.len(), 10);
    }

    #[test]
    fn experiment_names_have_canonical_length() {
        for experiment in ExperimentId::ALL {
            let name = experiment_name(experiment);

            assert_eq!(name.len(), 3);
            assert!(name.starts_with('E'));
            assert!(name.is_ascii());
        }
    }

    // ============================================================
    // Candidate Availability
    // ============================================================

    #[test]
    fn availability_matches_explicit_candidate_features() {
        let expected = [
            cfg!(feature = "e01"),
            cfg!(feature = "e02"),
            cfg!(feature = "e03"),
            cfg!(feature = "e04"),
            cfg!(feature = "e05"),
            cfg!(feature = "e06"),
            cfg!(feature = "e07"),
            cfg!(feature = "e08"),
            cfg!(feature = "e09"),
            cfg!(feature = "e10"),
        ];

        let actual = ExperimentId::ALL.map(experiment_enabled);

        assert_eq!(actual, expected);
    }

    #[test]
    fn at_least_one_candidate_is_available() {
        assert!(enabled_experiment_count() > 0);
    }

    #[test]
    fn candidate_count_never_exceeds_canonical_count() {
        assert!(enabled_experiment_count() <= 10);
    }

    #[test]
    fn candidate_iterator_contains_only_enabled_models() {
        for experiment in enabled_experiments() {
            assert!(experiment_enabled(experiment));
        }
    }

    #[test]
    fn candidate_iterator_preserves_canonical_order() {
        let expected: Vec<_> = ExperimentId::ALL
            .into_iter()
            .filter(|&id| experiment_enabled(id))
            .collect();

        let actual: Vec<_> = enabled_experiments().collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn candidate_iterator_supports_reverse_order() {
        let mut expected: Vec<_> = enabled_experiments().collect();

        expected.reverse();

        let actual: Vec<_> = enabled_experiments().rev().collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn candidate_count_matches_iterator_length() {
        assert_eq!(enabled_experiment_count(), enabled_experiments().count(),);
    }

    #[test]
    fn candidate_iterator_is_repeatable() {
        let first: Vec<_> = enabled_experiments().collect();

        let second: Vec<_> = enabled_experiments().collect();

        assert_eq!(first, second);
    }

    // ============================================================
    // Complete Development Configuration
    // ============================================================

    #[cfg(feature = "all")]
    #[test]
    fn complete_build_enables_all_candidates() {
        assert_eq!(enabled_experiment_count(), 10,);
    }

    // ============================================================
    // Hybrid Candidate Isolation
    // ============================================================

    #[cfg(all(feature = "e07", not(feature = "e01"),))]
    #[test]
    fn hybrid_lr_does_not_implicitly_enable_lexical_lr() {
        assert!(experiment_enabled(ExperimentId::E07));
        assert!(!experiment_enabled(ExperimentId::E01));
    }

    #[cfg(all(feature = "e07", not(feature = "e04"),))]
    #[test]
    fn hybrid_lr_does_not_implicitly_enable_structural_lr() {
        assert!(experiment_enabled(ExperimentId::E07));
        assert!(!experiment_enabled(ExperimentId::E04));
    }

    #[cfg(all(feature = "e08", not(feature = "e02"),))]
    #[test]
    fn hybrid_gb_does_not_implicitly_enable_lexical_gb() {
        assert!(experiment_enabled(ExperimentId::E08));
        assert!(!experiment_enabled(ExperimentId::E02));
    }

    #[cfg(all(feature = "e08", not(feature = "e05"),))]
    #[test]
    fn hybrid_gb_does_not_implicitly_enable_structural_gb() {
        assert!(experiment_enabled(ExperimentId::E08));
        assert!(!experiment_enabled(ExperimentId::E05));
    }

    #[cfg(all(feature = "e09", not(feature = "e03"),))]
    #[test]
    fn hybrid_mlp_does_not_implicitly_enable_lexical_mlp() {
        assert!(experiment_enabled(ExperimentId::E09));
        assert!(!experiment_enabled(ExperimentId::E03));
    }

    #[cfg(all(feature = "e09", not(feature = "e06"),))]
    #[test]
    fn hybrid_mlp_does_not_implicitly_enable_structural_mlp() {
        assert!(experiment_enabled(ExperimentId::E09));
        assert!(!experiment_enabled(ExperimentId::E06));
    }

    // ============================================================
    // CNN Candidate Isolation
    // ============================================================

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_candidate_is_explicitly_available() {
        assert!(experiment_enabled(ExperimentId::E10));
    }
}
