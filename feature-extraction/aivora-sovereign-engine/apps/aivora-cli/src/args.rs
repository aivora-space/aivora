//! Command-line parsing for the Aivora native application.
//!
//! Argument parsing performs no filesystem operations, artifact
//! loading, source ingestion, or native predictive execution.
//!
//! Filesystem paths preserve their original operating-system
//! encoding. Textual options require valid UTF-8.
//!
//! Model options are collected without resolving deployment
//! configuration. Resolution belongs to the command execution
//! boundary.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use crate::config::ModelOptions;
use crate::error::{CliError, CliResult};
use crate::{ExperimentId, experiment_name};

// ================================================================
// Output Configuration
// ================================================================

/// Supported public output representations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputFormat {
    /// Human-readable terminal output.
    #[default]
    Human,

    /// Structured, machine-readable JSON output.
    Json,
}

impl OutputFormat {
    /// Returns the canonical command-line representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Json => "json",
        }
    }
}

/// Terminal color selection policy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorChoice {
    /// Enable colors only for an appropriate terminal.
    #[default]
    Auto,

    /// Explicitly enable terminal colors.
    Always,

    /// Disable terminal colors.
    Never,
}

impl ColorChoice {
    /// Returns the canonical command-line representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }

    /// Resolves color policy using caller-supplied environment state.
    ///
    /// Explicit color selection takes precedence over automatic
    /// terminal detection and the NO_COLOR convention.
    #[must_use]
    pub const fn enabled(self, is_terminal: bool, no_color: bool) -> bool {
        match self {
            Self::Auto => is_terminal && !no_color,
            Self::Always => true,
            Self::Never => false,
        }
    }
}

/// Validated output presentation preferences.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OutputOptions {
    /// Requested public output representation.
    pub format: OutputFormat,

    /// Requested terminal color policy.
    pub color: ColorChoice,
}

impl OutputOptions {
    /// Determines whether terminal colors should be emitted.
    ///
    /// JSON output never contains terminal escape sequences,
    /// independently of the requested color policy.
    #[must_use]
    pub const fn use_color(self, is_terminal: bool, no_color: bool) -> bool {
        match self.format {
            OutputFormat::Json => false,
            OutputFormat::Human => self.color.enabled(is_terminal, no_color),
        }
    }
}

// ================================================================
// Application Command Options
// ================================================================

/// Options for a pairwise source-code comparison.
#[derive(Debug, Clone)]
pub struct CompareOptions {
    /// Path to the first source fragment.
    pub first: PathBuf,

    /// Path to the second source fragment.
    pub second: PathBuf,

    /// Explicit or bundled native deployment options.
    pub model: ModelOptions,

    /// Output presentation preferences.
    pub output: OutputOptions,
}

/// Options for verified model inspection.
#[derive(Debug, Clone)]
pub struct InspectOptions {
    /// Explicit or bundled native deployment options.
    pub model: ModelOptions,

    /// Output presentation preferences.
    pub output: OutputOptions,
}

/// Validated application command.
///
/// Parsing does not establish that referenced files exist or
/// that model artifacts match their expected identities.
#[derive(Debug, Clone)]
pub enum Command {
    /// Display command-line documentation.
    Help,

    /// Display executable identity and package version.
    Version,

    /// Compare two local source files.
    Compare(CompareOptions),

    /// Initialize and inspect a verified model.
    Inspect(InspectOptions),

    /// List explicitly enabled experimental candidates.
    Models(OutputOptions),
}

// ================================================================
// Internal Command Selection
// ================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandKind {
    Compare,
    Inspect,
    Models,
}

// ================================================================
// Public Argument Parser
// ================================================================

/// Parses operating-system arguments into a validated command.
///
/// The supplied arguments must exclude the executable path.
///
/// Supported informational commands are `help`, `--help`, `-h`,
/// `version`, `--version`, and `-V`.
///
/// Execution commands are `compare`, `inspect`, and `models`.
///
/// Options may appear before or after positional source paths.
/// A standalone `--` terminates option parsing.
///
/// # Errors
///
/// Returns a usage error when commands, options, argument counts,
/// or textual values violate the application command contract.
///
/// Deployment completeness and candidate availability are
/// checked separately during model configuration resolution.
pub fn parse_args<I>(arguments: I) -> CliResult<Command>
where
    I: IntoIterator<Item = OsString>,
{
    let mut arguments = arguments.into_iter();

    let first = arguments
        .next()
        .ok_or(CliError::Usage("no command supplied; use --help"))?;

    let kind = match first.to_str() {
        Some("help" | "--help" | "-h") => {
            require_end(&mut arguments)?;
            return Ok(Command::Help);
        }

        Some("version" | "--version" | "-V") => {
            require_end(&mut arguments)?;
            return Ok(Command::Version);
        }

        Some("compare") => CommandKind::Compare,
        Some("inspect") => CommandKind::Inspect,
        Some("models") => CommandKind::Models,

        _ => {
            return Err(CliError::Usage("unknown command; use --help"));
        }
    };

    parse_command(kind, arguments)
}

// ================================================================
// Execution Command Parsing
// ================================================================

fn parse_command<I>(kind: CommandKind, mut arguments: I) -> CliResult<Command>
where
    I: Iterator<Item = OsString>,
{
    let mut model = ModelOptions::new();

    let mut format = None;
    let mut color = None;

    let mut first = None;
    let mut second = None;

    let mut positional_only = false;

    while let Some(argument) = arguments.next() {
        if !positional_only && argument == OsStr::new("--") {
            positional_only = true;
            continue;
        }

        if !positional_only && argument.as_encoded_bytes().starts_with(b"-") {
            match argument.to_str() {
                Some("--experiment") => {
                    let value = next_value(
                        &mut arguments,
                        "missing --experiment value",
                    )?;

                    let experiment = parse_experiment(&value)?;

                    set_once(
                        &mut model.experiment,
                        experiment,
                        "duplicate --experiment",
                    )?;
                }

                Some("--model") => {
                    let value =
                        next_value(&mut arguments, "missing --model value")?;

                    set_once(
                        &mut model.model,
                        PathBuf::from(value),
                        "duplicate --model",
                    )?;
                }

                Some("--model-sha256") => {
                    let value = next_value(
                        &mut arguments,
                        "missing --model-sha256 value",
                    )?;

                    let digest = value.into_string().map_err(|_| {
                        CliError::Usage("model digest must be valid UTF-8")
                    })?;

                    set_once(
                        &mut model.model_sha256,
                        digest,
                        "duplicate --model-sha256",
                    )?;
                }

                Some("--vocabulary") => {
                    let value = next_value(
                        &mut arguments,
                        "missing --vocabulary value",
                    )?;

                    set_once(
                        &mut model.vocabulary,
                        PathBuf::from(value),
                        "duplicate --vocabulary",
                    )?;
                }

                Some("--format") => {
                    let value =
                        next_value(&mut arguments, "missing --format value")?;

                    set_once(
                        &mut format,
                        parse_format(&value)?,
                        "duplicate --format",
                    )?;
                }

                Some("--color") => {
                    let value =
                        next_value(&mut arguments, "missing --color value")?;

                    set_once(
                        &mut color,
                        parse_color(&value)?,
                        "duplicate --color",
                    )?;
                }

                _ => {
                    return Err(CliError::Usage("unknown option; use --help"));
                }
            }

            continue;
        }

        if kind != CommandKind::Compare {
            return Err(CliError::Usage(
                "this command accepts no positional paths",
            ));
        }

        if argument.is_empty() {
            return Err(CliError::Usage("source path cannot be empty"));
        }

        if first.is_none() {
            first = Some(PathBuf::from(argument));
        } else if second.is_none() {
            second = Some(PathBuf::from(argument));
        } else {
            return Err(CliError::Usage(
                "compare requires exactly two source paths",
            ));
        }
    }

    let output = OutputOptions {
        format: format.unwrap_or_default(),
        color: color.unwrap_or_default(),
    };

    if output.format == OutputFormat::Json
        && output.color == ColorChoice::Always
    {
        return Err(CliError::Usage(
            "--color always is incompatible with JSON output",
        ));
    }

    match kind {
        CommandKind::Compare => {
            let first = first.ok_or(CliError::Usage(
                "compare requires a first source path",
            ))?;

            let second = second.ok_or(CliError::Usage(
                "compare requires a second source path",
            ))?;

            Ok(Command::Compare(CompareOptions {
                first,
                second,
                model,
                output,
            }))
        }

        CommandKind::Inspect => {
            Ok(Command::Inspect(InspectOptions { model, output }))
        }

        CommandKind::Models => {
            if model.has_explicit_options() {
                return Err(CliError::Usage(
                    "models does not accept model options",
                ));
            }

            Ok(Command::Models(output))
        }
    }
}

// ================================================================
// Argument Helpers
// ================================================================

fn require_end<I>(arguments: &mut I) -> CliResult<()>
where
    I: Iterator<Item = OsString>,
{
    if arguments.next().is_some() {
        return Err(CliError::Usage(
            "informational commands must be used alone",
        ));
    }

    Ok(())
}

fn next_value<I>(
    arguments: &mut I,
    diagnostic: &'static str,
) -> CliResult<OsString>
where
    I: Iterator<Item = OsString>,
{
    let value = arguments.next().ok_or(CliError::Usage(diagnostic))?;

    if value.is_empty() || value.as_encoded_bytes().starts_with(b"-") {
        return Err(CliError::Usage(diagnostic));
    }

    Ok(value)
}

fn set_once<T>(
    destination: &mut Option<T>,
    value: T,
    diagnostic: &'static str,
) -> CliResult<()> {
    if destination.is_some() {
        return Err(CliError::Usage(diagnostic));
    }

    *destination = Some(value);

    Ok(())
}

fn parse_experiment(value: &OsStr) -> CliResult<ExperimentId> {
    let text = value
        .to_str()
        .ok_or(CliError::Usage("experiment identifier must be valid UTF-8"))?;

    ExperimentId::ALL
        .into_iter()
        .find(|&id| experiment_name(id) == text)
        .ok_or(CliError::Usage("experiment must be E01 through E10"))
}

fn parse_format(value: &OsStr) -> CliResult<OutputFormat> {
    match value.to_str() {
        Some("human") => Ok(OutputFormat::Human),
        Some("json") => Ok(OutputFormat::Json),

        _ => Err(CliError::Usage("output format must be human or json")),
    }
}

fn parse_color(value: &OsStr) -> CliResult<ColorChoice> {
    match value.to_str() {
        Some("auto") => Ok(ColorChoice::Auto),
        Some("always") => Ok(ColorChoice::Always),
        Some("never") => Ok(ColorChoice::Never),

        _ => Err(CliError::Usage(
            "color policy must be auto, always, or never",
        )),
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(values: &[&str]) -> CliResult<Command> {
        parse_args(values.iter().copied().map(OsString::from))
    }

    fn compare(values: &[&str]) -> CompareOptions {
        let Command::Compare(options) = parse(values).unwrap() else {
            panic!("expected compare command");
        };

        options
    }

    #[test]
    fn help_aliases_are_supported() {
        for value in ["help", "--help", "-h"] {
            assert!(matches!(parse(&[value]), Ok(Command::Help),));
        }
    }

    #[test]
    fn version_aliases_are_supported() {
        for value in ["version", "--version", "-V"] {
            assert!(matches!(parse(&[value]), Ok(Command::Version),));
        }
    }

    #[test]
    fn informational_commands_reject_additional_arguments() {
        for value in ["--help", "--version"] {
            assert!(parse(&[value, "compare"]).is_err());
        }
    }

    #[test]
    fn missing_command_is_rejected() {
        assert!(parse(&[]).unwrap_err().is_usage());
    }

    #[test]
    fn unknown_command_is_rejected() {
        assert!(parse(&["unknown"]).is_err());
    }

    #[test]
    fn compare_preserves_source_path_order() {
        let options = compare(&["compare", "a.py", "b.py"]);

        assert_eq!(options.first, PathBuf::from("a.py"));
        assert_eq!(options.second, PathBuf::from("b.py"));
    }

    #[test]
    fn compare_defaults_to_bundled_configuration() {
        let options = compare(&["compare", "a.py", "b.py"]);

        assert!(!options.model.has_explicit_options());
        assert_eq!(options.output, OutputOptions::default());
    }

    #[test]
    fn compare_requires_exactly_two_paths() {
        for arguments in [
            vec!["compare"],
            vec!["compare", "a.py"],
            vec!["compare", "a.py", "b.py", "c.py"],
        ] {
            assert!(parse(&arguments).is_err());
        }
    }

    #[test]
    fn empty_source_path_is_rejected() {
        assert!(parse(&["compare", "", "b.py"]).is_err());
    }

    #[test]
    fn paths_containing_spaces_are_preserved() {
        let options = compare(&[
            "compare",
            "my sources/first file.py",
            "my sources/second file.py",
        ]);

        assert_eq!(options.first, PathBuf::from("my sources/first file.py"),);

        assert_eq!(options.second, PathBuf::from("my sources/second file.py"),);
    }

    #[test]
    fn identical_source_paths_are_permitted() {
        let options = compare(&["compare", "a.py", "a.py"]);

        assert_eq!(options.first, options.second);
    }

    #[test]
    fn options_can_precede_positional_paths() {
        let options = compare(&["compare", "--format", "json", "a.py", "b.py"]);

        assert_eq!(options.output.format, OutputFormat::Json);
    }

    #[test]
    fn options_can_follow_positional_paths() {
        let options = compare(&["compare", "a.py", "b.py", "--color", "never"]);

        assert_eq!(options.output.color, ColorChoice::Never);
    }

    #[test]
    fn options_can_appear_between_source_paths() {
        let options = compare(&["compare", "a.py", "--format", "json", "b.py"]);

        assert_eq!(options.first, PathBuf::from("a.py"));
        assert_eq!(options.second, PathBuf::from("b.py"));
    }

    #[test]
    fn separator_preserves_hyphen_prefixed_paths() {
        let options = compare(&["compare", "--", "-first.py", "--second.py"]);

        assert_eq!(options.first, PathBuf::from("-first.py"));

        assert_eq!(options.second, PathBuf::from("--second.py"),);
    }

    #[test]
    fn option_names_after_separator_are_positional() {
        let options = compare(&["compare", "--", "--format", "json"]);

        assert_eq!(options.first, PathBuf::from("--format"));
        assert_eq!(options.second, PathBuf::from("json"));
    }

    #[test]
    fn explicit_model_arguments_are_preserved() {
        let digest = "ab".repeat(32);

        let options = compare(&[
            "compare",
            "a.py",
            "b.py",
            "--experiment",
            "E10",
            "--model",
            "models/E10.bin",
            "--model-sha256",
            &digest,
            "--vocabulary",
            "models/vocabulary.json",
        ]);

        assert_eq!(options.model.experiment, Some(ExperimentId::E10),);

        assert_eq!(
            options.model.model_sha256.as_deref(),
            Some(digest.as_str()),
        );

        assert_eq!(
            options.model.vocabulary,
            Some(PathBuf::from("models/vocabulary.json")),
        );
    }

    #[test]
    fn parsing_does_not_resolve_partial_model_options() {
        let options =
            compare(&["compare", "a.py", "b.py", "--experiment", "E01"]);

        assert!(options.model.has_explicit_options());
        assert!(options.model.model.is_none());
    }

    #[test]
    fn inspect_accepts_model_options() {
        let command = parse(&[
            "inspect",
            "--experiment",
            "E07",
            "--model",
            "model.bin",
            "--model-sha256",
            &"ab".repeat(32),
        ])
        .unwrap();

        let Command::Inspect(options) = command else {
            panic!("expected inspect command");
        };

        assert_eq!(options.model.experiment, Some(ExperimentId::E07),);
    }

    #[test]
    fn inspect_defaults_to_bundled_configuration() {
        let Command::Inspect(options) = parse(&["inspect"]).unwrap() else {
            panic!("expected inspect command");
        };

        assert!(!options.model.has_explicit_options());
    }

    #[test]
    fn models_supports_structured_output() {
        let Command::Models(options) =
            parse(&["models", "--format", "json"]).unwrap()
        else {
            panic!("expected models command");
        };

        assert_eq!(options.format, OutputFormat::Json);
    }

    #[test]
    fn models_rejects_explicit_model_configuration() {
        for option in
            ["--experiment", "--model", "--model-sha256", "--vocabulary"]
        {
            let value = if option == "--experiment" {
                "E01"
            } else {
                "fixture"
            };

            assert!(parse(&["models", option, value]).is_err());
        }
    }

    #[test]
    fn noncomparison_commands_reject_positional_paths() {
        assert!(parse(&["models", "a.py"]).is_err());
        assert!(parse(&["inspect", "a.py"]).is_err());
    }

    #[test]
    fn duplicate_options_are_rejected() {
        for (flag, value) in [
            ("--experiment", "E01"),
            ("--model", "model.bin"),
            ("--model-sha256", "digest"),
            ("--vocabulary", "vocabulary.json"),
            ("--format", "json"),
            ("--color", "never"),
        ] {
            assert!(
                parse(&["compare", "a.py", "b.py", flag, value, flag, value,])
                    .is_err()
            );
        }
    }

    #[test]
    fn missing_option_values_are_rejected() {
        for option in [
            "--experiment",
            "--model",
            "--model-sha256",
            "--vocabulary",
            "--format",
            "--color",
        ] {
            assert!(parse(&["inspect", option]).is_err());
        }
    }

    #[test]
    fn another_option_cannot_replace_a_missing_value() {
        assert!(parse(&["inspect", "--model", "--format", "json",]).is_err());
    }

    #[test]
    fn unknown_options_are_rejected() {
        assert!(parse(&["compare", "a.py", "b.py", "--unknown",]).is_err());
    }

    #[test]
    fn invalid_experiment_identifiers_are_rejected() {
        for value in ["E00", "E11", "e01", "E1", "01"] {
            assert!(parse(&["inspect", "--experiment", value,]).is_err());
        }
    }

    #[test]
    fn all_canonical_experiment_identifiers_are_parseable() {
        for id in ExperimentId::ALL {
            assert_eq!(
                parse_experiment(OsStr::new(experiment_name(id)),).unwrap(),
                id,
            );
        }
    }

    #[test]
    fn invalid_output_formats_are_rejected() {
        for value in ["JSON", "csv", "xml", ""] {
            assert!(parse(&["models", "--format", value]).is_err());
        }
    }

    #[test]
    fn invalid_color_policies_are_rejected() {
        for value in ["yes", "false", "AUTO", ""] {
            assert!(parse(&["models", "--color", value]).is_err());
        }
    }

    #[test]
    fn json_rejects_forced_terminal_colors() {
        assert!(
            parse(&["models", "--format", "json", "--color", "always",])
                .is_err()
        );
    }

    #[test]
    fn automatic_color_requires_terminal_support() {
        assert!(ColorChoice::Auto.enabled(true, false));
        assert!(!ColorChoice::Auto.enabled(false, false));
        assert!(!ColorChoice::Auto.enabled(true, true));
    }

    #[test]
    fn explicit_color_policy_overrides_automatic_detection() {
        assert!(ColorChoice::Always.enabled(false, true));
        assert!(!ColorChoice::Never.enabled(true, false));
    }

    #[test]
    fn json_output_never_enables_terminal_colors() {
        for color in
            [ColorChoice::Auto, ColorChoice::Always, ColorChoice::Never]
        {
            let options = OutputOptions {
                format: OutputFormat::Json,
                color,
            };

            assert!(!options.use_color(true, false));
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_source_paths_are_preserved() {
        use std::os::unix::ffi::OsStringExt;

        let path = OsString::from_vec(vec![b'a', b'.', b'p', b'y', 0xff]);

        let Command::Compare(options) = parse_args([
            OsString::from("compare"),
            path.clone(),
            OsString::from("second.py"),
        ])
        .unwrap() else {
            panic!("expected compare command");
        };

        assert_eq!(options.first, PathBuf::from(path));
    }
}
