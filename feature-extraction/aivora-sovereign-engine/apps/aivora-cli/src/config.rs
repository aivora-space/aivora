//! Deployment configuration for the Aivora CLI.
//!
//! This module resolves explicit developer configurations and
//! independently approved bundled production configurations into
//! the canonical native engine initialization contract.
//!
//! # Configuration Precedence
//!
//! If any explicit model option is supplied, the complete explicit
//! configuration is required.
//!
//! Explicit configuration is never supplemented with bundled
//! defaults.
//!
//! When no explicit model options are present, the compiled
//! production deployment is used if one has been configured.
//!
//! # Bundled Deployment
//!
//! Production artifact identity is pinned in the executable.
//!
//! Artifact paths are resolved relative to the executable location
//! rather than the current working directory.
//!
//! The expected artifact digest is never calculated from the
//! untrusted model immediately before verification.
//!
//! # Verification Boundary
//!
//! Successful configuration resolution establishes canonical
//! initialization metadata.
//!
//! It does not establish artifact existence, artifact integrity,
//! model compatibility, or successful vocabulary initialization.
//!
//! Those operations remain the responsibility of the canonical
//! native engine.
//!
//! # Scientific Isolation
//!
//! This module does not select experimental candidates or modify
//! learned model parameters and classification thresholds.

use std::env;
use std::path::{Path, PathBuf};

use aivora_engine::{ArtifactDigest, EngineConfig, ExperimentId};

use crate::{experiment_enabled, experiment_name};

use crate::error::{CliError, CliResult};

// ================================================================
// Distribution Layout
// ================================================================

/// Directory containing models in the native CLI distribution.
///
/// This directory is resolved relative to the executable.
pub const MODEL_DIRECTORY: &str = "models";

/// Canonical vocabulary filename for sequence-based models.
pub const VOCABULARY_FILENAME: &str = "vocabulary.json";

// ================================================================
// Compiled Production Configuration
// ================================================================

/// Independently approved production deployment.
///
/// This value remains absent until the scientific selection
/// process has been completed and its artifact identity approved.
///
/// A production release must configure the selected experiment
/// and its trusted canonical artifact digest.
///
/// No experimental candidate is selected implicitly.
pub const BUNDLED_DEPLOYMENT: Option<BundledDeployment> = None;

// ================================================================
// Deployment Origin
// ================================================================

/// Origin of a resolved native model configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeploymentOrigin {
    /// Configuration supplied explicitly by the caller.
    Explicit,

    /// Configuration embedded in the installed executable.
    Bundled,
}

impl DeploymentOrigin {
    /// Returns the stable textual deployment-origin identity.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Bundled => "bundled",
        }
    }
}

// ================================================================
// Explicit Model Options
// ================================================================

/// Optional model-related command-line arguments.
///
/// The argument parser accumulates these values before resolving
/// the complete native deployment configuration.
///
/// An empty value represents a request for the compiled production
/// deployment.
///
/// A partially populated value is rejected instead of being
/// combined with bundled defaults.
#[derive(Debug, Default, Clone)]
pub struct ModelOptions {
    /// Explicit canonical experimental identity.
    pub experiment: Option<ExperimentId>,

    /// Explicit path to the native model artifact.
    pub model: Option<PathBuf>,

    /// Independently trusted hexadecimal model SHA-256 digest.
    pub model_sha256: Option<String>,

    /// Explicit sequence-model vocabulary path.
    ///
    /// Required for E10 and prohibited for numerical candidates.
    pub vocabulary: Option<PathBuf>,
}

impl ModelOptions {
    /// Constructs an empty set of model-related arguments.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            experiment: None,
            model: None,
            model_sha256: None,
            vocabulary: None,
        }
    }

    /// Returns whether any explicit model option was supplied.
    ///
    /// This includes a vocabulary supplied independently of other
    /// model arguments.
    #[must_use]
    pub const fn has_explicit_options(&self) -> bool {
        self.experiment.is_some()
            || self.model.is_some()
            || self.model_sha256.is_some()
            || self.vocabulary.is_some()
    }

    /// Resolves the complete native deployment configuration.
    ///
    /// Explicit configuration takes precedence over a compiled
    /// production deployment.
    ///
    /// Explicit configuration does not access the executable
    /// location or open model files.
    ///
    /// Bundled configuration resolves the executable location but
    /// does not open or verify model files.
    ///
    /// # Errors
    ///
    /// Returns an application error when:
    ///
    /// - Explicit model options are incomplete.
    /// - The requested candidate is not enabled.
    /// - Canonical engine configuration is invalid.
    /// - No production deployment is configured.
    /// - The compiled production configuration is invalid.
    /// - The executable location cannot be resolved.
    pub fn resolve(self) -> CliResult<DeploymentConfig> {
        if self.has_explicit_options() {
            return self.resolve_explicit();
        }

        let deployment =
            BUNDLED_DEPLOYMENT.ok_or(CliError::BundleUnavailable)?;

        let executable = env::current_exe().map_err(CliError::ExecutableIo)?;

        deployment.resolve_at(&executable)
    }

    /// Resolves a complete explicit model configuration.
    ///
    /// No bundled values are consulted.
    ///
    /// Relative filesystem paths retain the caller's original
    /// working-directory semantics.
    ///
    /// # Errors
    ///
    /// Returns a usage or canonical configuration error when
    /// explicit model options are missing or invalid.
    pub fn resolve_explicit(self) -> CliResult<DeploymentConfig> {
        let Self {
            experiment,
            model,
            model_sha256,
            vocabulary,
        } = self;

        let experiment = experiment.ok_or(CliError::IncompleteModelOptions)?;

        let model = model.ok_or(CliError::IncompleteModelOptions)?;

        let digest = model_sha256.ok_or(CliError::IncompleteModelOptions)?;

        if !experiment_enabled(experiment) {
            return Err(CliError::UnsupportedExperiment { experiment });
        }

        let engine_config =
            EngineConfig::from_hex(experiment, model, &digest, vocabulary)
                .map_err(CliError::Configuration)?;

        Ok(DeploymentConfig {
            origin: DeploymentOrigin::Explicit,
            engine_config,
        })
    }
}

// ================================================================
// Compiled Bundled Deployment
// ================================================================

/// Trusted production deployment identity.
///
/// The experiment and expected artifact digest are supplied
/// by the release configuration.
///
/// Artifact filenames are derived from canonical experimental
/// identities rather than caller-controlled path fragments.
///
/// The expected digest must originate from an independently
/// approved release manifest.
///
/// Constructing this value does not verify an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundledDeployment {
    experiment: ExperimentId,
    model_sha256: &'static str,
}

impl BundledDeployment {
    /// Constructs a compile-time production deployment identity.
    ///
    /// The digest is validated when the deployment is resolved.
    ///
    /// This constructor is deliberately usable in constant
    /// expressions to support pinned release configuration.
    #[must_use]
    pub const fn new(
        experiment: ExperimentId,
        model_sha256: &'static str,
    ) -> Self {
        Self {
            experiment,
            model_sha256,
        }
    }

    /// Returns the designated production experiment.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.experiment
    }

    /// Returns the pinned hexadecimal artifact identity.
    #[must_use]
    pub const fn model_sha256(self) -> &'static str {
        self.model_sha256
    }

    /// Returns whether the production model requires vocabulary.
    #[must_use]
    pub fn requires_vocabulary(self) -> bool {
        self.experiment == ExperimentId::E10
    }

    /// Resolves the deployment relative to an executable path.
    ///
    /// The executable path must be absolute and identify a
    /// named filesystem entry.
    ///
    /// The deployment layout is:
    ///
    /// ```text
    /// installation/
    /// ├── aivora
    /// └── models/
    ///     ├── E01.bin
    ///     └── vocabulary.json
    /// ```
    ///
    /// The vocabulary is configured only when required by the
    /// designated experiment.
    ///
    /// This operation performs no artifact or vocabulary loading.
    ///
    /// # Errors
    ///
    /// Returns an operational configuration error when the
    /// designated candidate is unavailable, the executable path
    /// is invalid, or the compiled engine configuration cannot
    /// be constructed.
    pub fn resolve_at(self, executable: &Path) -> CliResult<DeploymentConfig> {
        if !experiment_enabled(self.experiment) {
            return Err(CliError::InvalidBundle(
                "bundled experiment is not enabled in this build",
            ));
        }

        if !executable.is_absolute() || executable.file_name().is_none() {
            return Err(CliError::InvalidBundle(
                "executable path must be absolute and named",
            ));
        }

        let directory = executable.parent().ok_or(CliError::InvalidBundle(
            "executable has no installation directory",
        ))?;

        let model_directory = directory.join(MODEL_DIRECTORY);

        let model_filename =
            format!("{}.bin", experiment_name(self.experiment),);

        let artifact_path = model_directory.join(model_filename);

        let vocabulary_path = if self.requires_vocabulary() {
            Some(model_directory.join(VOCABULARY_FILENAME))
        } else {
            None
        };

        let engine_config = EngineConfig::from_hex(
            self.experiment,
            artifact_path,
            self.model_sha256,
            vocabulary_path,
        )
        .map_err(CliError::BundledConfiguration)?;

        Ok(DeploymentConfig {
            origin: DeploymentOrigin::Bundled,
            engine_config,
        })
    }
}

// ================================================================
// Resolved Deployment Configuration
// ================================================================

/// Validated application-level native deployment configuration.
///
/// This type preserves the origin of the configuration and owns
/// the canonical engine initialization metadata.
///
/// The contained configuration has not necessarily been loaded
/// or verified against actual filesystem contents.
#[derive(Debug, Clone)]
pub struct DeploymentConfig {
    origin: DeploymentOrigin,
    engine_config: EngineConfig,
}

impl DeploymentConfig {
    /// Returns the configuration origin.
    #[must_use]
    pub const fn origin(&self) -> DeploymentOrigin {
        self.origin
    }

    /// Returns whether this configuration is bundled.
    #[must_use]
    pub const fn is_bundled(&self) -> bool {
        matches!(self.origin, DeploymentOrigin::Bundled,)
    }

    /// Borrows the canonical engine initialization configuration.
    #[must_use]
    pub const fn engine_config(&self) -> &EngineConfig {
        &self.engine_config
    }

    /// Consumes the deployment configuration.
    ///
    /// The returned native configuration can be passed directly
    /// to the canonical engine initialization operation.
    #[must_use]
    pub fn into_engine_config(self) -> EngineConfig {
        self.engine_config
    }

    /// Returns the canonical configured experiment.
    #[must_use]
    pub fn experiment(&self) -> ExperimentId {
        self.engine_config.experiment()
    }

    /// Borrows the configured model artifact path.
    #[must_use]
    pub fn artifact_path(&self) -> &Path {
        self.engine_config.artifact_path()
    }

    /// Borrows the expected model artifact digest.
    ///
    /// This value is trusted configuration metadata, not evidence
    /// that the referenced artifact has already been verified.
    #[must_use]
    pub fn artifact_digest(&self) -> &ArtifactDigest {
        self.engine_config.artifact_digest()
    }

    /// Borrows the configured vocabulary path when required.
    #[must_use]
    pub fn vocabulary_path(&self) -> Option<&Path> {
        self.engine_config.vocabulary_path()
    }

    /// Returns whether the configured model requires vocabulary.
    #[must_use]
    pub fn requires_vocabulary(&self) -> bool {
        self.experiment() == ExperimentId::E10
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use crate::enabled_experiments;

    const FIXTURE_DIGEST: &str = concat!(
        "abababababababababababababababab",
        "abababababababababababababababab",
    );

    fn first_enabled() -> ExperimentId {
        enabled_experiments()
            .next()
            .expect("at least one candidate must be enabled")
    }

    fn explicit_options(experiment: ExperimentId) -> ModelOptions {
        let vocabulary = if experiment == ExperimentId::E10 {
            Some(PathBuf::from("fixtures/vocabulary.json"))
        } else {
            None
        };

        ModelOptions {
            experiment: Some(experiment),
            model: Some(PathBuf::from("fixtures/model.bin")),
            model_sha256: Some(FIXTURE_DIGEST.to_owned()),
            vocabulary,
        }
    }

    fn executable_path() -> PathBuf {
        env::current_dir()
            .unwrap()
            .join("fixture-installation")
            .join(format!("aivora{}", env::consts::EXE_SUFFIX))
    }

    // ============================================================
    // Model Options
    // ============================================================

    #[test]
    fn new_model_options_are_empty() {
        let options = ModelOptions::new();

        assert!(!options.has_explicit_options());
    }

    #[test]
    fn default_model_options_are_empty() {
        let options = ModelOptions::default();

        assert!(!options.has_explicit_options());
    }

    #[test]
    fn every_explicit_option_activates_explicit_mode() {
        let cases = [
            ModelOptions {
                experiment: Some(first_enabled()),
                ..ModelOptions::default()
            },
            ModelOptions {
                model: Some(PathBuf::from("model.bin")),
                ..ModelOptions::default()
            },
            ModelOptions {
                model_sha256: Some(FIXTURE_DIGEST.to_owned()),
                ..ModelOptions::default()
            },
            ModelOptions {
                vocabulary: Some(PathBuf::from("vocabulary.json")),
                ..ModelOptions::default()
            },
        ];

        for options in cases {
            assert!(options.has_explicit_options());

            assert!(matches!(
                options.resolve(),
                Err(CliError::IncompleteModelOptions),
            ));
        }
    }

    #[test]
    fn incomplete_explicit_options_never_use_bundle_defaults() {
        let experiment = first_enabled();

        let mut options = explicit_options(experiment);

        options.model_sha256 = None;

        assert!(matches!(
            options.resolve(),
            Err(CliError::IncompleteModelOptions),
        ));
    }

    #[test]
    fn unavailable_bundle_requires_explicit_options() {
        // Remains compatible with future production builds.
        if BUNDLED_DEPLOYMENT.is_none() {
            assert!(matches!(
                ModelOptions::new().resolve(),
                Err(CliError::BundleUnavailable),
            ));
        }
    }

    // ============================================================
    // Explicit Deployment Resolution
    // ============================================================

    #[test]
    fn every_enabled_candidate_supports_explicit_configuration() {
        for experiment in enabled_experiments() {
            let config = explicit_options(experiment).resolve().unwrap();

            assert_eq!(config.origin(), DeploymentOrigin::Explicit,);

            assert!(!config.is_bundled());

            assert_eq!(config.experiment(), experiment,);

            assert_eq!(config.artifact_digest(), &[0xab; 32],);

            assert_eq!(config.artifact_path(), Path::new("fixtures/model.bin"),);
        }
    }

    #[test]
    fn explicit_resolution_preserves_relative_paths() {
        let options = explicit_options(first_enabled());

        let expected = options.model.as_ref().unwrap().clone();

        let config = options.resolve().unwrap();

        assert_eq!(config.artifact_path(), expected.as_path(),);

        assert!(!config.artifact_path().is_absolute());
    }

    #[test]
    fn explicit_resolution_preserves_absolute_paths() {
        let mut options = explicit_options(first_enabled());

        let path = env::current_dir().unwrap().join("fixture.bin");

        options.model = Some(path.clone());

        let config = options.resolve().unwrap();

        assert_eq!(config.artifact_path(), path.as_path(),);
    }

    #[test]
    fn invalid_explicit_digest_is_a_configuration_error() {
        let mut options = explicit_options(first_enabled());

        options.model_sha256 = Some("not-a-digest".to_owned());

        let error = options.resolve().unwrap_err();

        assert!(matches!(&error, CliError::Configuration(_),));

        assert!(error.is_usage());
    }

    #[test]
    fn empty_explicit_model_path_is_rejected() {
        let mut options = explicit_options(first_enabled());

        options.model = Some(PathBuf::new());

        assert!(matches!(options.resolve(), Err(CliError::Configuration(_)),));
    }

    #[test]
    fn uppercase_hexadecimal_preserves_digest_identity() {
        let mut options = explicit_options(first_enabled());

        options.model_sha256 = Some(FIXTURE_DIGEST.to_ascii_uppercase());

        let config = options.resolve().unwrap();

        assert_eq!(config.artifact_digest(), &[0xab; 32],);
    }

    #[test]
    fn explicit_configuration_is_independent_of_bundle() {
        let config = explicit_options(first_enabled()).resolve().unwrap();

        assert_eq!(config.origin(), DeploymentOrigin::Explicit,);

        assert_eq!(config.artifact_path(), Path::new("fixtures/model.bin"),);
    }

    // ============================================================
    // Candidate Availability
    // ============================================================

    #[test]
    fn disabled_candidates_are_rejected_explicitly() {
        for experiment in ExperimentId::ALL {
            if experiment_enabled(experiment) {
                continue;
            }

            let error = explicit_options(experiment).resolve().unwrap_err();

            assert!(matches!(
                error,
                CliError::UnsupportedExperiment {
                    experiment: actual,
                } if actual == experiment
            ));
        }
    }

    #[cfg(all(feature = "e07", not(feature = "e01"),))]
    #[test]
    fn hybrid_build_rejects_constituent_candidate() {
        assert!(matches!(
            explicit_options(ExperimentId::E01).resolve(),
            Err(CliError::UnsupportedExperiment {
                experiment: ExperimentId::E01,
            }),
        ));
    }

    // ============================================================
    // Vocabulary Requirements
    // ============================================================

    #[test]
    fn numerical_candidates_reject_vocabulary_options() {
        for experiment in enabled_experiments() {
            if experiment == ExperimentId::E10 {
                continue;
            }

            let mut options = explicit_options(experiment);

            options.vocabulary = Some(PathBuf::from("unexpected.json"));

            assert!(matches!(
                options.resolve(),
                Err(CliError::Configuration(_)),
            ));
        }
    }

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_requires_explicit_vocabulary() {
        let mut options = explicit_options(ExperimentId::E10);

        options.vocabulary = None;

        assert!(matches!(options.resolve(), Err(CliError::Configuration(_)),));
    }

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_preserves_explicit_vocabulary_path() {
        let config = explicit_options(ExperimentId::E10).resolve().unwrap();

        assert!(config.requires_vocabulary());

        assert_eq!(
            config.vocabulary_path(),
            Some(Path::new("fixtures/vocabulary.json")),
        );
    }

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_rejects_empty_vocabulary_path() {
        let mut options = explicit_options(ExperimentId::E10);

        options.vocabulary = Some(PathBuf::new());

        assert!(matches!(options.resolve(), Err(CliError::Configuration(_)),));
    }

    // ============================================================
    // Bundled Deployment Identity
    // ============================================================

    #[test]
    fn bundled_identity_can_be_constructed_at_compile_time() {
        const DEPLOYMENT: BundledDeployment =
            BundledDeployment::new(ExperimentId::E01, FIXTURE_DIGEST);

        assert_eq!(DEPLOYMENT.experiment(), ExperimentId::E01,);

        assert_eq!(DEPLOYMENT.model_sha256(), FIXTURE_DIGEST,);
    }

    #[test]
    fn bundled_configuration_uses_executable_directory() {
        let executable = executable_path();

        let directory = executable.parent().unwrap();

        for experiment in enabled_experiments() {
            let deployment = BundledDeployment::new(experiment, FIXTURE_DIGEST);

            let config = deployment.resolve_at(&executable).unwrap();

            let expected = directory
                .join(MODEL_DIRECTORY)
                .join(format!("{}.bin", experiment_name(experiment),));

            assert!(config.is_bundled());

            assert_eq!(config.origin(), DeploymentOrigin::Bundled,);

            assert_eq!(config.artifact_path(), expected.as_path(),);

            assert_eq!(config.artifact_digest(), &[0xab; 32],);
        }
    }

    #[test]
    fn bundled_vocabulary_matches_candidate_requirements() {
        let executable = executable_path();

        let directory = executable.parent().unwrap();

        let expected =
            directory.join(MODEL_DIRECTORY).join(VOCABULARY_FILENAME);

        for experiment in enabled_experiments() {
            let config = BundledDeployment::new(experiment, FIXTURE_DIGEST)
                .resolve_at(&executable)
                .unwrap();

            if experiment == ExperimentId::E10 {
                assert!(config.requires_vocabulary());

                assert_eq!(config.vocabulary_path(), Some(expected.as_path()),);
            } else {
                assert!(!config.requires_vocabulary());

                assert!(config.vocabulary_path().is_none(),);
            }
        }
    }

    #[test]
    fn bundled_digest_is_independent_of_filesystem_contents() {
        let deployment =
            BundledDeployment::new(first_enabled(), FIXTURE_DIGEST);

        let config = deployment.resolve_at(&executable_path()).unwrap();

        // Resolution uses the pinned expected digest without
        // reading or hashing the referenced artifact.
        assert_eq!(config.artifact_digest(), &[0xab; 32],);
    }

    #[test]
    fn invalid_bundled_digest_is_operational() {
        let deployment = BundledDeployment::new(first_enabled(), "invalid");

        let error = deployment.resolve_at(&executable_path()).unwrap_err();

        assert!(matches!(&error, CliError::BundledConfiguration(_),));

        assert!(!error.is_usage());
    }

    #[test]
    fn relative_executable_paths_are_rejected() {
        let deployment =
            BundledDeployment::new(first_enabled(), FIXTURE_DIGEST);

        for path in ["aivora", "./aivora", "bin/aivora", ""] {
            assert!(matches!(
                deployment.resolve_at(Path::new(path)),
                Err(CliError::InvalidBundle(_)),
            ));
        }
    }

    #[test]
    fn unnamed_executable_path_is_rejected() {
        let deployment =
            BundledDeployment::new(first_enabled(), FIXTURE_DIGEST);

        let executable = executable_path();

        let root = executable.ancestors().last().unwrap();

        assert!(matches!(
            deployment.resolve_at(root),
            Err(CliError::InvalidBundle(_)),
        ));
    }

    #[test]
    fn disabled_bundled_candidates_are_operational_errors() {
        for experiment in ExperimentId::ALL {
            if experiment_enabled(experiment) {
                continue;
            }

            let deployment = BundledDeployment::new(experiment, FIXTURE_DIGEST);

            let error = deployment.resolve_at(&executable_path()).unwrap_err();

            assert!(matches!(&error, CliError::InvalidBundle(_),));

            assert!(!error.is_usage());
        }
    }

    // ============================================================
    // Native Configuration Ownership
    // ============================================================

    #[test]
    fn consuming_configuration_preserves_native_metadata() {
        let config = explicit_options(first_enabled()).resolve().unwrap();

        let experiment = config.experiment();
        let digest = *config.artifact_digest();

        let native = config.into_engine_config();

        assert_eq!(native.experiment(), experiment,);

        assert_eq!(native.artifact_digest(), &digest,);
    }

    #[test]
    fn cloned_configuration_preserves_deployment_identity() {
        let config = explicit_options(first_enabled()).resolve().unwrap();

        let cloned = config.clone();

        assert_eq!(cloned.origin(), config.origin());

        assert_eq!(cloned.experiment(), config.experiment(),);

        assert_eq!(cloned.artifact_path(), config.artifact_path(),);

        assert_eq!(cloned.artifact_digest(), config.artifact_digest(),);

        assert_eq!(cloned.vocabulary_path(), config.vocabulary_path(),);
    }

    #[test]
    fn deployment_origin_names_are_stable() {
        assert_eq!(DeploymentOrigin::Explicit.as_str(), "explicit",);

        assert_eq!(DeploymentOrigin::Bundled.as_str(), "bundled",);
    }

    // ============================================================
    // Non-UTF-8 Filesystem Paths
    // ============================================================

    #[cfg(unix)]
    #[test]
    fn explicit_paths_preserve_operating_system_encoding() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let mut options = explicit_options(first_enabled());

        let path = PathBuf::from(OsString::from_vec(vec![
            b'm', b'o', b'd', b'e', b'l', 0xff,
        ]));

        options.model = Some(path.clone());

        let config = options.resolve().unwrap();

        assert_eq!(config.artifact_path(), path.as_path(),);
    }
}
