from conan import ConanFile
from conan.tools.cmake import CMakeDeps, CMakeToolchain


class DeepLearningConan(ConanFile):
    name = "deep-learning"
    settings = "os", "compiler", "build_type", "arch"

    def requirements(self):
        self.requires("cli11/2.4.2")
        self.requires("nlohmann_json/3.11.3")
        self.requires("onnx/1.20.1")  # ONNX protobuf schema + model checker, for export
        self.test_requires("gtest/1.15.0")

    def generate(self):
        tc = CMakeToolchain(self)
        # We maintain our own CMakePresets.json; don't let Conan write CMakeUserPresets.json.
        tc.user_presets_path = False
        tc.generate()
        CMakeDeps(self).generate()
