use super::Res;
use crate::train::{cox, km};
use serde::Deserialize;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    time: Vec<f64>,
    event: Vec<f64>,
    x: Option<Vec<Vec<f64>>>,
}
fn parse(s: &str) -> Res<Input> {
    if !s.trim_start().starts_with('{') {
        return Err("expected a survival JSON object".into());
    }
    Ok(serde_json::from_str(s)?)
}
pub(super) fn km_summary(s: &str, _: &str) -> Res<String> {
    let data = parse(s)?;
    if data.x.is_some() {
        return Err("KM takes time and event only".into());
    }
    km::validate(&data.time, &data.event)?;
    let rows = km::curve(&data.time, &data.event);
    let first = rows
        .iter()
        .find(|r| r.survival <= 0.5 + 4. * f64::EPSILON)
        .map(|r| r.time);
    Ok(serde_json::to_string(
        &serde_json::json!({"first_at_half":first,"curve":rows}),
    )?)
}
fn lr_count<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    usize::deserialize(d).map(Some)
}
pub(super) fn cox_summary(s: &str, _: &str) -> Res<String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        time: Vec<f64>,
        event: Vec<f64>,
        x: Vec<Vec<f64>>,
        #[serde(default)]
        ties: cox::Ties,
        #[serde(default, deserialize_with = "lr_count")]
        lr_last: Option<usize>,
        #[serde(default)]
        slope_cov: bool,
    }
    if !s.trim_start().starts_with('{') {
        return Err("expected a Cox JSON object".into());
    }
    let d: Request = serde_json::from_str(s)?;
    let report = match d.lr_last {
        Some(k) => cox::summary_with_lr_cov(&d.x, &d.time, &d.event, d.ties, k, d.slope_cov)?,
        None => cox::summary_cov(&d.x, &d.time, &d.event, d.ties, d.slope_cov)?,
    };
    Ok(report.to_string())
}
pub(super) fn cox_zph(s: &str, _: &str) -> Res<String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        time: Vec<f64>,
        event: Vec<f64>,
        x: Vec<Vec<f64>>,
        #[serde(default)]
        transform: cox::zph::Transform,
        #[serde(default)]
        ties: cox::Ties,
    }
    if !s.trim_start().starts_with('{') {
        return Err("expected a Cox diagnostic JSON object".into());
    }
    let d: Request = serde_json::from_str(s)?;
    Ok(cox::zph::diagnose_with_ties(&d.x, &d.time, &d.event, d.transform, d.ties)?.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zph_ties() {
        let result=cox_zph(r#"{"time":[1,1,2,2,3,3,4,4],"event":[1,1,1,0,1,1,1,0],"x":[[1],[0],[0],[1],[1],[0],[0],[1]]}"#,"").unwrap();
        let v: serde_json::Value = serde_json::from_str(&result).unwrap();
        assert!((v["global"]["chisq"].as_f64().unwrap() - 0.46285714285714286).abs() < 1e-8);
        assert_eq!(v["residuals"][2]["row_id"], 3);
        assert_eq!(v["residuals"][2]["time"], 0.25);
    }
    #[test]
    fn cox_ties_contract() {
        let input = r#"{"time":[1,1,1,2,2,3,3,4,4,5,5,6],"event":[1,1,0,1,1,1,0,1,1,1,0,1],"x":[[0],[1],[0],[1],[1],[0],[1],[0],[0],[1],[0],[0]],"ties":"efron"}"#;
        let report = |s: &str| {
            serde_json::from_str::<serde_json::Value>(&cox_summary(s, "").unwrap()).unwrap()
        };
        let with_lr = |k: &str| input.replace('}', &format!(r#","lr_last":{k}}}"#));
        let mut tested = report(&with_lr("1"));
        let lr = tested.as_object_mut().unwrap().remove("lr_test").unwrap();
        assert_eq!(tested, report(input));
        assert!(tested.get("slope_cov").is_none());
        let v = report(&input.replace('}', r#","slope_cov":true}"#));
        assert!(
            (v["slope_cov"][0].as_f64().unwrap() - v["terms"][0]["se"].as_f64().unwrap().powi(2))
                .abs()
                < 1e-10
        );
        assert_eq!(lr["df"], 1);
        assert!((lr["chisq"].as_f64().unwrap() - 0.9014234462209743).abs() < 1e-10);
        assert!((lr["p"].as_f64().unwrap() - 0.3424003194634758).abs() < 1e-9);
        for invalid in ["0", "2", "1.5", "null", "-1"] {
            assert!(cox_summary(&with_lr(invalid), "").is_err());
        }
        let breslow = input.replace("efron", "breslow");
        assert_eq!(
            report(&breslow),
            report(&input.replace(r#","ties":"efron""#, ""))
        );
        let unique = input.replace("[1,1,1,2,2,3,3,4,4,5,5,6]", "[1,2,3,4,5,6,7,8,9,10,11,12]");
        assert_eq!(
            report(&unique)["terms"],
            report(&unique.replace("efron", "breslow"))["terms"]
        );
        for bad in ["null", "1", r#""exact""#] {
            let s = input.replace(r#""efron""#, bad);
            assert!(cox_summary(&s, "").is_err());
            assert!(cox_zph(&s, "").is_err());
        }
        assert!(km_summary(r#"{"time":[1],"event":[1],"ties":"efron"}"#, "").is_err());
    }
    #[test]
    fn zph_invalid() {
        for s in [
            r#"{"time":[1,1,1,1,1,1,1,1],"event":[1,1,1,0,1,1,1,0],"x":[[1],[0],[0],[1],[1],[0],[0],[1]]}"#,
            r#"{"time":[1,1,2,2,3,3,4,4],"event":[1,1,1,0,1,1,1,0],"x":[[1],[0],[0],[1],[1],[0],[0],[1]],"transform":"other"}"#,
            r#"{}"#,
        ] {
            assert!(cox_zph(s, "").is_err());
        }
    }
    #[test]
    fn survival_invalid() {
        for s in [
            r#"{"time":[1],"event":[]}"#,
            r#"{"time":[1],"event":[2]}"#,
            r#"{"time":[1],"event":[1],"weight":[1]}"#,
        ] {
            assert!(km_summary(s, "").is_err())
        }
        for x in [
            vec![vec![1.]; 4],
            vec![vec![], vec![1.], vec![2.], vec![0.]],
            vec![vec![1.], vec![1.], vec![0.], vec![0.]],
        ] {
            assert!(cox::summary(&x, &[1., 2., 3., 4.], &[1.; 4]).is_err())
        }
    }
    #[test]
    fn survival_censor() {
        let a = km::curve(&[1., 1., 2., 3.], &[0., 1., 0., 1.]);
        assert_eq!(
            (a[0].risk, a[0].events, a[0].censored, a[1].risk),
            (4, 1, 1, 2)
        );
        assert_eq!(a[1].survival, 0.75);
        assert_eq!(a[2].lower, None);
    }
}
