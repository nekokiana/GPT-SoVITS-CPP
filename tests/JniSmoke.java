import io.github.nekokiana.gsv.Gsv;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Paths;

class JniSmoke {
    public static void main(String[] args) throws Exception {
        try (Gsv engine = new Gsv(args[0])) {
            engine.registerModel("voice", args[0]);
            if (!engine.status().contains("voice")) throw new AssertionError();
            if (args.length == 1) {
                try {
                    engine.synthesize("{}", new byte[]{1});
                    throw new AssertionError("Invalid input accepted");
                } catch (IllegalArgumentException ex) {
                    if (!ex.getMessage().contains("Empty text")) throw ex;
                    System.out.println("JNI validation passed");
                }
                return;
            }
            byte[] ref = Files.readAllBytes(Paths.get(args[1]));
            for (String version : new String[]{"v2ProPlus", "v5turbo"}) {
                String options = "{\"version\":\"" + version + "\",\"text\":\"你好，今天天气很好。\",\"seed\":5213,"
                    + "\"prompt\":\"Hello everyone. It is a beautiful day to go for a walk in the park.\","
                    + "\"promptLang\":\"en\",\"steps\":4}";
                engine.setReference(ref);
                engine.load("{\"modelId\":\"voice\",\"version\":\"" + version +
                    "\",\"lowMemory\":" + version.equals("v5turbo") + "}");
                byte[] wav = engine.synthesize(options);
                engine.unload();
                if (!engine.status().contains("\"sessions\":0")) throw new AssertionError();
                int rate = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN).getInt(24);
                if (wav.length < 32000 || wav[0] != 'R' ||
                    rate != (version.equals("v2ProPlus") ? 32000 : 48000)) throw new AssertionError();
                boolean audible = false;
                for (int i = 44; i < wav.length; ++i) audible |= wav[i] != 0;
                if (!audible) throw new AssertionError("Silent WAV");
                System.out.println(version + " " + rate + " Hz, " + wav.length + " bytes");
            }
        }
    }
}
