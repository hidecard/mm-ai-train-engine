//! JPEG decoder tests.
//!
//! Fixture provenance: the base64 JPEGs below were generated 2026-12-17
//! with Python Pillow 10.2.0 (libjpeg) from synthetic images (gradients,
//! rectangles, a filled circle), except RESTART_16X16, which Pillow
//! cannot emit (no restart-interval option): it was hand-encoded
//! DC-only blocks reusing Pillow's DQT/DHT segments, with DRI=1 and
//! RST0-RST2 markers, and verified to decode in Pillow/libjpeg to the
//! exact quadrant values asserted here. Expected means/pixels are
//! Pillow's decode converted to `L` (BT.601), so tolerances cover
//! nearest-neighbour chroma upsampling vs libjpeg's fancy upsampling.

use mm_ai_train_engine::jpeg::{decode_jpeg, is_jpeg};

fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let clean: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut out = Vec::new();
    for chunk in clean.chunks(4) {
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        let mut acc = 0u32;
        for &c in chunk {
            acc = (acc << 6) | val(c);
        }
        acc <<= 6 * pad;
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
    }
    out
}

/// 32x24 colour, 4:2:0, quality 90: gradient + white ellipse.
const COLOR_420: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAYACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4e0nwT0/d/pX19+zN/wAE+PEPxu0MeItQ1KHwr4ZmiY2N+0S3ct3IsrRsqwrIpRVMb5ZyDnbtDAkr59pPgnp+7/Sv2q0SPTotGsE0hbVNJW3jFmtkFEAh2jyxHt+XZtxjHGMYr9BzXP61uWi9X1PE4az6rXpOVGVmrH5f/Gv9gjXPgnpi61Y6lD4o8OxRqby+EK2klrIZFRVMRkYsrF0wyknO7IUAFvMdJ8Ffd/d/pX7I6pHZS6ZeJqSwPpzQuLlboKYjFtO8Pu424znPGM5r869J8FdP3f6V8diM7qwh+9lqf0lwbxViG3TxD1jbXvf/ACMPSfBP3f3f6V9E/Bz4o658PNJTSJLVNV0eJCLa2JELQMXLsQ4UlgSzZDZ7YIAIJRXw+Kx1eLumf5r8K5ti6EoypzszqfGnxB1j4hWY09LVdM0uRR59uGErSsGDAlyoIAKjAGO+ScgDG0nwV9393+lFFfD4/H4io3KUj+p+HcyxM2pOWp//2Q==";

/// 16x16 colour, 4:4:4, quality 95: red field, blue square.
const COLOR_444: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAQABADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4m8a+Nf8AhD/s3/Es+0faN/8Ay22bdu3/AGTn736V0eB/gf8A8Rm/tD/hQ+q/VfZf8uva8/tfaf8ATyny8vs/O9+ltf7w8W/Fv/iFv1L/AGL6x9Y9p/y89ny+z9n/ANO53vz+Vrdb6Hgrxr/wmH2n/iWfZ/s+z/ltv3bt3+yMfd/Wjxw8D/8AiDP9n/8ACh9a+te1/wCXXsuT2Xs/+nlTm5vaeVrdb6HhJ4t/8RS+u/7F9X+r+z/5ee05vae0/wCncLW5PO9+ltTxr4K/4TD7N/xM/s/2ff8A8sd+7dt/2hj7v60eB/jh/wAQZ/tD/hP+tfWvZf8AL32XJ7L2n/Tupzc3tPK1ut9Dxb8JP+IpfUv9t+r/AFf2n/Lv2nN7T2f/AE8ha3J53v0tqeCvBX/CH/af+Jn9o+0bP+WOzbt3f7Rz979KPHDxw/4jN/Z//Cf9V+q+1/5e+15/a+z/AOndPl5fZ+d79LanhJ4Sf8Qt+u/7b9Y+sez/AOXfs+X2ftP+nk735/K1ut9P/9k=";

/// 24x16 colour, 4:2:2, quality 90: green top half, white bottom half.
const COLOR_422: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQABgDASEAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDEor8nP5ECigD9RqK/WD+uwooA/9k=";

/// 32x16 colour, 4:1:1, quality 90: blue left half, yellow right half.
const COLOR_411: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDzyiiiv6TPHPvOiiiv8Zz+gz//2Q==";

/// 32x32 grayscale, quality 92: black filled circle on white (shapes-like).
const GRAY_CIRCLE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/wAALCAAgACABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/AP1Tryr41/tT/s+/s7fZY/jH8UdK8P3d7saCw2y3d88b+Ztm+y26STCEmGRfNKeXuXbu3EAnwU/an/Z9/aJ+1R/Bz4o6V4gu7Le09htltL5I08vdN9luEjmMIM0a+aE8vc23duBA9Vryr9qf41/8M7fs++NvjHHp/wBtu/D+nj7BA0XmRvfTypb2vmr5kZMInmiMm1w3lh9uWwD/ADmeP/H/AIy+KfjLVviD8QfEN3rniHXLg3N9fXJG+V8AAAABURVCoiKAiIqqoVVAB4A8f+MvhZ4y0n4g/D7xDd6H4h0O4FzY31sRvifBBBBBV0ZSyOjAo6MysGViD/Rn+yx8a/8Ahon9n3wT8Y5NP+xXfiDTz9vgWLy40voJXt7ryl8yQiEzwymPc5byym7DZAP2p/gp/wANE/s++Nvg5HqH2K78QaePsE7S+XGl9BKlxa+a3lyEQmeGISbULeWX24bBH85nj/wB4y+FnjLVvh98QfD13ofiHQ7g219Y3IG+J8AggglXRlKujqSjoyspZWBJ4A8AeMvin4y0n4ffD7w9d654h1y4FtY2NsBvlfBJJJIVEVQzu7EIiKzMVVSR/Rn+yx8FP+Gdv2ffBPwck1D7bd+H9PP2+dZfMje+nle4uvKby4yYRPNKI9yBvLCbstkn1WvKvjX+yx+z7+0T9lk+Mfwu0rxBd2WxYL/dLaXyRp5m2H7VbvHMYQZpG8ov5e5t23cAQfBT9lj9n39nb7VJ8HPhdpXh+7vd6z3+6W7vnjfy90P2q4eSYQkwxt5Qfy9y7tu4kn1Wv//Z";

/// 24x24 colour, 4:2:0, quality 88, optimize=True (custom Huffman tables).
const COLOR_OPTIMIZED: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAQDAwMDAgQDAwMEBAQFBgoGBgUFBgwICQcKDgwPDg4MDQ0PERYTDxAVEQ0NExoTFRcYGRkZDxIbHRsYHRYYGRj/2wBDAQQEBAYFBgsGBgsYEA0QGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBgYGBj/wAARCAAYABgDASIAAhEBAxEB/8QAFwABAQEBAAAAAAAAAAAAAAAAAAcECP/EACQQAAAEBgICAwAAAAAAAAAAAAEFERIAAgMEExQhQQcxFhcy/8QAFwEAAwEAAAAAAAAAAAAAAAAAAAUGB//EACMRAAEEAQMFAQEAAAAAAAAAAAECBBEhBQADYQYSMUFRcZH/2gAMAwEAAhEDEQA/AMRWV3xya0i0toZ7qqrKbglVAGYeZhAPQDFL+krrQf8AIaO1jXFrCx6fl7lReFavadQ8Jau+cvw7WOljVHsWZ6dorF6Vq9RYoxHqvqt8zfFq1PaExJgGZAPsePVXM38T9JdJMHrAO3Y7yuYEkdsEj0RdTdRFfeUjQrviY1qlplQwXVJH03BMigEwcyiIehCEUvzbq75MzDtY6uREexZWL2ivTpXJ3CLvB5BWRY7bpaYKhY5BIrgxI41A53HJxr/daIV3BJo8EA3yJg86mhWaXxMa0jItr4LqkrKjQmRQGUeJgEPQjFL+7brQZ8eo7WNMuyLHp+mNVF5Ry9L3CEGQwbHIqSt1thRHg2D+URI4NaMdnX+NSpDTdKQryKI/bBg8i/5qaGhpfHJrVMjKvnuqqPqNCVUAJQ4lAA9AEIQhkhCdtIQgQBQA8AaWbm4rcUVrMk2SfJP06//Z";

/// 13x11 colour, 4:2:0, quality 90 (odd size: MCU padding exercised).
const COLOR_ODD: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAALAA0DASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD0f4C/AXw/8UvB95quq3mpW9xDfvaqtnLGqFRHGwJDIxzlz39K82+L3g6y8AfETVtB0+WeaztPK2PcsrSHdCjnJUAdWPbpiuOor63LchzfB59ic0xOZyq4aomoUHC0abbi01Lmd7JNfCvi8j82rYrD1MLChCiozW8r6vfpb9eh/9k=";

/// 16x16 grayscale with DRI=1 / RST0-RST2; quadrant grays 152/104/140/116.
const RESTART_16X16: &str = "/9j/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/wAALCAAQABABAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/90ABAAB/9oACAEBAAA/APQK/9Dz+v/R6Cv/0ufr/9k=";

/// 16x16 progressive (SOF2): must be a clear error, not a decode.
const PROGRESSIVE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wgARCAAQABADASIAAhEBAxEB/8QAFAABAAAAAAAAAAAAAAAAAAAAAP/EABQBAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhADEAAAAQP/xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAEFAh//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/AX//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/AX//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAY/Ah//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/IR//2gAMAwEAAgADAAAAEAP/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAEDAQE/EH//xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oACAECAQE/EH//xAAUEAEAAAAAAAAAAAAAAAAAAAAg/9oACAEBAAE/EB//2Q==";

fn check(
    name: &str,
    fixture: &str,
    width: usize,
    height: usize,
    mean: f32,
    center: f32,
    corner: f32,
) {
    let bytes = b64(fixture);
    assert!(is_jpeg(&bytes), "{name}: is_jpeg");
    let img = decode_jpeg(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!((img.width, img.height), (width, height), "{name} size");
    assert_eq!(img.pixels.len(), width * height, "{name} pixel count");
    assert!(
        img.pixels.iter().all(|p| (0.0..=1.0).contains(p)),
        "{name}: pixels out of 0..=1"
    );
    let got_mean = img.pixels.iter().sum::<f32>() / img.pixels.len() as f32;
    let got_center = img.pixels[(height / 2) * width + width / 2];
    let got_corner = img.pixels[0];
    assert!(
        (got_mean - mean).abs() < 0.01,
        "{name} mean {got_mean:.4} vs libjpeg {mean:.4}"
    );
    assert!(
        (got_center - center).abs() < 0.03,
        "{name} center {got_center:.4} vs libjpeg {center:.4}"
    );
    assert!(
        (got_corner - corner).abs() < 0.03,
        "{name} corner {got_corner:.4} vs libjpeg {corner:.4}"
    );
}

#[test]
fn decodes_colour_subsampling_variants() {
    check("4:2:0", COLOR_420, 32, 24, 0.6023, 0.9922, 0.0627);
    check("4:4:4", COLOR_444, 16, 16, 0.2893, 0.2000, 0.3137);
    check("4:2:2", COLOR_422, 24, 16, 0.7020, 0.9412, 0.4627);
    check("4:1:1", COLOR_411, 32, 16, 0.5824, 0.7608, 0.4039);
    check(
        "optimized Huffman",
        COLOR_OPTIMIZED,
        24,
        24,
        0.5792,
        0.8157,
        0.4588,
    );
    check("odd 13x11", COLOR_ODD, 13, 11, 0.5392, 0.8863, 0.4392);
}

#[test]
fn decodes_grayscale_shapes_image() {
    check("gray circle", GRAY_CIRCLE, 32, 32, 0.6991, 0.0, 1.0);
    let img = decode_jpeg(&b64(GRAY_CIRCLE)).unwrap();
    // Shapes-like: dark centre, light corners, survives CNN resize.
    assert!(img.pixels[16 * 32 + 16] < 0.05);
    assert!(img.pixels[0] > 0.95 && img.pixels[31 * 32 + 31] > 0.95);
    let small = img.resized_square(8);
    assert_eq!((small.width, small.height), (8, 8));
    assert!(small.pixels[4 * 8 + 4] < 0.2);
}

#[test]
fn decodes_restart_markers() {
    let img = decode_jpeg(&b64(RESTART_16X16)).unwrap();
    assert_eq!((img.width, img.height), (16, 16));
    // Exact in libjpeg; DC-only blocks, so near-exact here too. This
    // fails if DC prediction is not reset at each RSTn.
    let quadrants = [
        (4, 4, 152.0 / 255.0),
        (12, 4, 104.0 / 255.0),
        (4, 12, 140.0 / 255.0),
        (12, 12, 116.0 / 255.0),
    ];
    for (x, y, want) in quadrants {
        let got = img.pixels[y * 16 + x];
        assert!((got - want).abs() < 0.01, "({x},{y}) {got:.4} vs {want:.4}");
    }
    let mean = img.pixels.iter().sum::<f32>() / img.pixels.len() as f32;
    assert!((mean - 0.5020).abs() < 0.01, "mean {mean:.4}");
}

#[test]
fn rejects_unsupported_variants_with_clear_errors() {
    let err = decode_jpeg(&b64(PROGRESSIVE)).unwrap_err().to_string();
    assert!(err.contains("progressive"), "{err}");

    // 12-bit SOF0 header.
    let mut twelve = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 12, 0, 16, 0, 16, 1, 1, 0x11, 0,
    ];
    let err = decode_jpeg(&twelve).unwrap_err().to_string();
    assert!(err.contains("12-bit"), "{err}");

    // Arithmetic coding: SOF9 and DAC markers.
    twelve[3] = 0xC9;
    twelve[6] = 8;
    let err = decode_jpeg(&twelve).unwrap_err().to_string();
    assert!(err.contains("arithmetic"), "{err}");
    let dac = [0xFF, 0xD8, 0xFF, 0xCC, 0, 4, 0, 0];
    let err = decode_jpeg(&dac).unwrap_err().to_string();
    assert!(err.contains("arithmetic"), "{err}");

    // 4-component (CMYK) SOF0.
    let cmyk = [
        0xFF, 0xD8, 0xFF, 0xC0, 0, 17, 8, 0, 16, 0, 16, 4, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1, 4,
        0x11, 1,
    ];
    let err = decode_jpeg(&cmyk).unwrap_err().to_string();
    assert!(err.contains("4-component"), "{err}");

    // Absurd dimensions hit the pixel cap before any allocation.
    let huge = [
        0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0xEA, 0x60, 0xEA, 0x60, 1, 1, 0x11, 0,
    ];
    let err = decode_jpeg(&huge).unwrap_err().to_string();
    assert!(err.contains("too large"), "{err}");
}

#[test]
fn rejects_non_jpeg_and_truncated_input() {
    assert!(!is_jpeg(b""));
    assert!(!is_jpeg(b"\x89PNG\r\n\x1a\n"));
    assert!(decode_jpeg(b"").is_err());
    assert!(decode_jpeg(b"not a jpeg at all").is_err());
    assert!(decode_jpeg(&[0xFF, 0xD8]).is_err());

    for fixture in [COLOR_420, GRAY_CIRCLE, RESTART_16X16] {
        let bytes = b64(fixture);
        // Every truncation: never panic; anything well short of the
        // complete scan must be an error (missing only EOI may pass).
        for n in 0..bytes.len() {
            let result = decode_jpeg(&bytes[..n]);
            if n + 8 < bytes.len() {
                assert!(result.is_err(), "prefix {n}/{} decoded", bytes.len());
            }
        }
        assert!(decode_jpeg(&bytes[..bytes.len() / 2]).is_err());
    }
}

#[test]
fn corrupt_input_never_panics() {
    // Deterministic single/multi-byte mutations across header + entropy.
    let bytes = b64(COLOR_420);
    let mut state = 0x2545_F491u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..500 {
        let mut mutated = bytes.clone();
        for _ in 0..1 + (next() % 4) {
            let i = (next() as usize) % mutated.len();
            mutated[i] = next() as u8;
        }
        // Ok (still decodable) or Err are both fine; a panic fails here.
        if let Ok(img) = decode_jpeg(&mutated) {
            assert_eq!(img.pixels.len(), img.width * img.height);
            assert!(img.pixels.iter().all(|p| p.is_finite()));
        }
    }
    // Pure garbage after SOI, and zeroed entropy data.
    assert!(decode_jpeg(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 0]).is_err());
    let mut zeroed = b64(GRAY_CIRCLE);
    for b in &mut zeroed[400..] {
        *b = 0;
    }
    let _ = decode_jpeg(&zeroed); // must not panic
}
