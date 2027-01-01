import io.github.nekokiana.gsv.Gsv;
import java.nio.file.Files;
import java.nio.file.Paths;

class JniSmoke {
    public static void main(String[] args) throws Exception {
        try (Gsv engine = new Gsv(args[0])) {
            byte[] wav = engine.synthesize("{\"text\":\"你好，今天天气很好。\",\"seed\":5213}",
                Files.readAllBytes(Paths.get(args[1])));
            if (wav.length < 64000 || wav[0] != 'R') throw new AssertionError();
            System.out.println("JNI WAV bytes " + wav.length);
        }
    }
}
