# BIPOD Live Camera Reference

Complete reference for all per-camera configuration options supported by `bipod-live.py`.

---

# ⚠️ Important Configuration Behaviour

Before configuring cameras, there are several behaviours worth understanding:

> **`classes` replaces the global class list. It does not merge with it.**

```yaml
detection:
  classes: [person, car, dog]

cameras:
  front_gate:
    classes: [person]
```

The `front_gate` camera will only detect:

```text
person
```

It will no longer detect:

```text
car
dog
```

---

> **`exclude` always wins over `classes`.**

```yaml
classes: [person, dog]
exclude: [dog]
```

Result:

```text
person
```

---

> **`classes: []` means accept everything.**

```yaml
classes: []
```

This is different from omitting `classes` entirely.

---

> **Missing `classes` means inherit the global list.**

```yaml
# classes omitted
```

---
